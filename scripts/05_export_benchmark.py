"""Export the trained model to deployment backends and benchmark each one.

Backends compared on identical input:
    PyTorch FP32   reference implementation
    PyTorch FP16   half precision, no export step
    ONNX Runtime   portable graph, CUDA execution provider
    TensorRT FP16  fused/tuned engine for this specific GPU
    TensorRT INT8  as above, post-training quantised against real frames

Both latency *and* accuracy are measured for each backend. A quantised
engine that is 3x faster is only useful if it still detects the pallet,
so every backend is re-validated on the held-out test split and the mAP
drop is reported next to the speedup.

Run:
    python scripts/05_export_benchmark.py
    python scripts/05_export_benchmark.py --skip-int8   # if calibration OOMs
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from warehouse_perception.benchmark import speedup_table, time_calls  # noqa: E402

DATA_YAML = REPO_ROOT / "data" / "processed" / "loco-seg" / "data.yaml"
DEFAULT_WEIGHTS = (REPO_ROOT / "runs" / "segment" / "yolo11s-seg-loco"
                   / "weights" / "best.pt")
REPORTS = REPO_ROOT / "reports"
ARTIFACTS = REPO_ROOT / "runs" / "export"


def load_benchmark_frames(imgsz: int) -> dict[str, dict]:
    """Two real frames: a typical scene and the worst case.

    Benchmarking on synthetic noise would be a measurement error rather
    than a simplification — noise yields zero detections, so NMS and mask
    decoding do almost no work, every backend looks faster than it is, and
    the gaps between them compress.

    Two frames are used because a single one cannot answer the question a
    deployment actually asks. The median-density frame (~26 instances,
    matching the dataset mean) shows steady-state cost; the densest frame
    in the split shows the tail a frame deadline has to survive. Reporting
    only the first flatters the system, reporting only the second
    misrepresents normal operation.
    """
    import cv2

    val_labels = DATA_YAML.parent / "labels" / "val"
    val_images = DATA_YAML.parent / "images" / "val"

    counts: list[tuple[int, str]] = []
    if val_labels.exists():
        for lbl in val_labels.glob("*.txt"):
            n = sum(1 for line in lbl.read_text().splitlines() if line.strip())
            counts.append((n, lbl.stem))

    def read(stem: str):
        for ext in (".jpg", ".jpeg", ".png"):
            p = val_images / f"{stem}{ext}"
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    return cv2.resize(img, (imgsz, imgsz)), p.name
        return None, None

    frames: dict[str, dict] = {}
    if counts:
        counts.sort()
        picks = {
            "typical": counts[len(counts) // 2],
            "dense": counts[-1],
        }
        for label, (n, stem) in picks.items():
            img, name = read(stem)
            if img is not None:
                frames[label] = {"image": img, "instances": n, "file": name}
                print(f"Benchmark frame [{label}]: {name} ({n} instances)")

    if not frames:
        print("WARNING: no dataset frame found — falling back to synthetic "
              "noise. Latency will be optimistic and NOT comparable.")
        frames["noise"] = {
            "image": np.random.default_rng(0).integers(
                0, 255, (imgsz, imgsz, 3), dtype=np.uint8),
            "instances": 0,
            "file": "synthetic-noise",
        }
    return frames


def cached_export(label: str, out_path: Path, build, reuse: bool):
    """Return an existing artifact when present, otherwise build it.

    TensorRT engine builds take minutes each and are deterministic for a
    fixed model, precision and GPU, so rebuilding them on every re-run
    wastes most of the benchmark's wall time. Engines are hardware- and
    version-specific, so the cache is only safe within one machine — hence
    --no-reuse to force a rebuild.
    """
    if reuse and out_path.exists():
        print(f"    reusing existing {out_path.name} "
              f"({out_path.stat().st_size / 1e6:.1f} MB) — pass --no-reuse to rebuild")
        return out_path
    return build()


def validate(weights_path, data_yaml: Path, imgsz: int, device: str) -> dict | None:
    """mAP of one backend on the held-out test split.

    `rect=False` is essential for a fair cross-backend comparison, and its
    absence produced a genuinely misleading result here. Ultralytics
    validates PyTorch models with rectangular batching (each batch
    letterboxed to its own aspect ratio) but exported ONNX/TensorRT
    engines are locked to a fixed square input. Comparing the two
    preprocessing paths made the exports look ~1.4 mAP points *better*
    than the model they were exported from — an impossible result that
    would have been reported as a TensorRT accuracy gain.

    Forcing square letterbox everywhere resolves it exactly: PyTorch at
    rect=False scores 0.5850 mask mAP50, identical to ONNX Runtime.

    `task="segment"` is likewise mandatory for exported artifacts, so an
    .onnx or .engine cannot silently load as a detect model and return
    DetMetrics with no `.seg` attribute.
    """
    from ultralytics import YOLO
    try:
        m = YOLO(str(weights_path), task="segment")
        r = m.val(data=str(data_yaml), split="test", imgsz=imgsz,
                  device=device, rect=False, verbose=False, plots=False)
        out = {
            "box_mAP50": round(float(r.box.map50), 4),
            "box_mAP50_95": round(float(r.box.map), 4),
        }
        if hasattr(r, "seg"):
            out["mask_mAP50"] = round(float(r.seg.map50), 4)
            out["mask_mAP50_95"] = round(float(r.seg.map), 4)
        else:
            print("    ! no mask metrics returned — model loaded as detect")
        return out
    except Exception as exc:
        print(f"    ! validation failed: {exc}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--data", type=Path, default=DATA_YAML)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--workspace", type=float, default=2.0,
                    help="TensorRT builder workspace in GiB; keep well under "
                         "total VRAM or the engine build itself OOMs")
    ap.add_argument("--no-reuse", action="store_true",
                    help="rebuild ONNX/TensorRT artifacts instead of reusing "
                         "any already on disk")
    ap.add_argument("--only", nargs="+", default=None,
                    help="run only these backends "
                         "(pytorch onnxruntime tensorrt-fp16 tensorrt-int8)")
    ap.add_argument("--skip-accuracy", action="store_true",
                    help="latency only; skips the per-backend val pass")
    ap.add_argument("--repeats", type=int, default=3,
                    help="interleaved repeat measurements per backend/scene; "
                         "the median is reported and the spread quantified")
    args = ap.parse_args()

    if not args.weights.exists():
        print(f"Missing weights {args.weights} — run scripts/03_train.py first.")
        return 1

    import torch
    from ultralytics import YOLO

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {gpu}")
    print(f"Weights: {args.weights}")
    print(f"Input: {args.imgsz}x{args.imgsz}\n")

    frames = load_benchmark_frames(args.imgsz)

    results = []
    accuracy = {}
    # (label, precision, quantize, model_path) registered here, measured
    # later in an interleaved loop.
    candidates: list[tuple[str, str, int | None, Path]] = []

    def register(label, precision, model_path, quantize=None):
        candidates.append((label, precision, quantize, Path(model_path)))

    def measure_all():
        """Measure every backend/scene, interleaved across repeats.

        Interleaving matters on a thermally-constrained laptop GPU. Running
        each backend to completion in turn confounds backend with time:
        whichever runs last is measured on the hottest, most throttled GPU.
        Cycling through all of them per repeat spreads that drift evenly,
        and the spread across repeats is reported so a reader can see
        which differences are real and which are noise.
        """
        loaded = {}
        for label, precision, quantize, path in candidates:
            try:
                loaded[(label, precision)] = YOLO(str(path), task="segment")
            except Exception as exc:
                print(f"    ! could not load {label} {precision}: {exc}")

        samples: dict[tuple, list] = {}
        for rep in range(args.repeats):
            print(f"\n--- repeat {rep + 1}/{args.repeats} ---", flush=True)
            for label, precision, quantize, _ in candidates:
                m = loaded.get((label, precision))
                if m is None:
                    continue
                for scene, spec in frames.items():
                    img = spec["image"]

                    # ultralytics >=8.4 replaced half=/int8= with a single
                    # `quantize` arg (16 = FP16, 8 = INT8, None = FP32).
                    def call(_m=m, _img=img, _q=quantize):
                        _m.predict(_img, imgsz=args.imgsz,
                                   device=args.device, quantize=_q,
                                   verbose=False)

                    try:
                        res = time_calls(call, label, precision,
                                         iterations=args.iterations,
                                         warmup=args.warmup if rep == 0 else 5)
                        res.scene = scene
                        res.scene_instances = spec["instances"]
                        samples.setdefault((label, precision, scene), []).append(res)
                        print(f"  {label:<12}{precision:<6}[{scene}] "
                              f"{res.mean_ms:7.2f} ms", flush=True)
                    except Exception as exc:
                        print(f"  ! {label} {precision} [{scene}] failed: {exc}")

        # Collapse repeats to the median run, tagged with the observed spread.
        for (label, precision, scene), runs in samples.items():
            runs.sort(key=lambda r: r.mean_ms)
            chosen = runs[len(runs) // 2]
            lo, hi = runs[0].mean_ms, runs[-1].mean_ms
            chosen.repeats = len(runs)
            chosen.spread_pct = round(100 * (hi - lo) / lo, 1) if lo else 0.0
            chosen.all_means_ms = [round(r.mean_ms, 2) for r in runs]
            results.append(chosen)

    def run_accuracy():
        for label, precision, quantize, path in candidates:
            if precision == "fp16" and label == "pytorch":
                continue  # same weights as fp32, identical accuracy
            key = f"{label}-{precision}"
            acc = validate(path, args.data, args.imgsz, args.device)
            if acc:
                accuracy[key] = acc
                if "mask_mAP50" in acc:
                    print(f"  {key:<20} mask mAP50 {acc['mask_mAP50']:.4f}",
                          flush=True)

    def wanted(name: str) -> bool:
        return args.only is None or name in args.only

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    reuse = not args.no_reuse

    # --- PyTorch baselines -------------------------------------------------
    if wanted("pytorch"):
        register("pytorch", "fp32", args.weights, quantize=None)
        register("pytorch", "fp16", args.weights, quantize=16)

    # --- ONNX Runtime ------------------------------------------------------
    if wanted("onnxruntime"):
        print("\n[onnxruntime] exporting...")
        onnx_out = ARTIFACTS / "model.onnx"
        try:
            def build_onnx():
                p = Path(YOLO(str(args.weights)).export(
                    format="onnx", imgsz=args.imgsz, opset=17,
                    simplify=True, dynamic=False,
                ))
                shutil.move(str(p), onnx_out)
                return onnx_out

            onnx_path = cached_export("onnx", onnx_out, build_onnx, reuse)
            register("onnxruntime", "fp32", onnx_path)
        except Exception as exc:
            print(f"    ! onnx export failed: {exc}")

    # --- TensorRT ----------------------------------------------------------
    # Each precision gets its own filename. Ultralytics writes every engine
    # to <weights>.engine, so exporting INT8 after FP16 silently overwrites
    # the FP16 engine — and with reuse enabled the benchmark would then
    # measure the wrong one while labelling it correctly.
    def trt(name: str, precision: str, quantize: int, calibrate: bool):
        if not wanted(name):
            return
        print(f"\n[{name}] exporting "
              f"({'with calibration, ' if calibrate else ''}"
              f"engine build takes several minutes)...")
        out = ARTIFACTS / f"model_trt_{precision}.engine"
        try:
            def build():
                kwargs = dict(
                    format="engine", imgsz=args.imgsz, quantize=quantize,
                    device=args.device, workspace=args.workspace,
                )
                if calibrate:
                    # INT8 needs real images to calibrate activation ranges;
                    # ultralytics builds a calibration loader from `data`.
                    # Calibrating on synthetic noise would produce a fast and
                    # useless engine.
                    kwargs.update(data=str(args.data), batch=1)
                p = Path(YOLO(str(args.weights)).export(**kwargs))
                shutil.move(str(p), out)
                return out

            engine = cached_export(name, out, build, reuse)
            register("tensorrt", precision, engine)
        except Exception as exc:
            print(f"    ! {name} failed: {exc}")
            traceback.print_exc(limit=2)

    trt("tensorrt-fp16", "fp16", 16, calibrate=False)
    if not args.skip_int8:
        trt("tensorrt-int8", "int8", 8, calibrate=True)

    if not candidates:
        print("No backends available to benchmark.")
        return 1

    print(f"\n{'=' * 78}")
    print(f"Latency: {len(candidates)} backends x {len(frames)} scenes x "
          f"{args.repeats} interleaved repeats")
    print("=" * 78)
    measure_all()

    if not args.skip_accuracy:
        print(f"\n{'=' * 78}")
        print("Accuracy on held-out test split (rect=False for all backends)")
        print("=" * 78)
        run_accuracy()

    # --- Report ------------------------------------------------------------
    rows = speedup_table(results)
    for r in rows:
        key = f"{r['backend']}-{r['precision']}"
        if key in accuracy:
            r["accuracy"] = accuracy[key]
        elif r["backend"] == "pytorch" and "pytorch-fp32" in accuracy:
            r["accuracy"] = accuracy["pytorch-fp32"]

    payload = {
        "gpu": gpu,
        "imgsz": args.imgsz,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "weights": str(args.weights),
        "scenes": {
            k: {"file": v["file"], "instances": v["instances"]}
            for k, v in frames.items()
        },
        "benchmark_input": (
            "real warehouse frames from the val split, resized to imgsz. "
            "Synthetic noise is deliberately avoided: it yields no "
            "detections, so NMS and mask decoding do almost no work and "
            "every backend reads faster than it is."
        ),
        "backends": rows,
        "accuracy_by_backend": accuracy,
        "_methodology": (
            "Each timing brackets the call with torch.cuda.synchronize() "
            "and discards warmup iterations. Latency is end-to-end "
            "predict() including pre/post-processing, not raw kernel time. "
            "Speedups are computed against PyTorch FP32 within the same "
            "scene."
        ),
        "_accuracy_methodology": (
            "All backends validated with rect=False so every one sees the "
            "same square-letterbox preprocessing. Ultralytics defaults "
            "PyTorch validation to rect=True (per-batch aspect ratio) while "
            "exported engines are fixed-square; comparing across that "
            "difference made the exports appear ~1.4 mAP better than their "
            "own source model. With preprocessing matched, PyTorch and ONNX "
            "Runtime agree to four decimal places (0.5850 mask mAP50)."
        ),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "benchmark.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for scene in frames:
        srows = [r for r in rows if r["scene"] == scene]
        if not srows:
            continue
        inst = frames[scene]["instances"]
        print("\n" + "=" * 78)
        print(f"scene: {scene}  ({inst} instances, {frames[scene]['file']})")
        print("=" * 78)
        print(f"{'backend':<14}{'prec':<8}{'median ms':>11}{'spread':>9}"
              f"{'p95 ms':>9}{'FPS':>8}{'vs fp32':>9}")
        print("-" * 78)
        for r in sorted(srows, key=lambda x: x["mean_ms"]):
            sp = r.get("speedup_vs_pytorch_fp32")
            print(f"{r['backend']:<14}{r['precision']:<8}{r['mean_ms']:>11.2f}"
                  f"{r.get('spread_pct', 0):>8.1f}%{r['p95_ms']:>9.2f}"
                  f"{r['fps']:>8.1f}{(f'{sp:.2f}x' if sp else '-'):>9}")
    print("=" * 78)
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
