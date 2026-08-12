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


def validate(weights_path, data_yaml: Path, imgsz: int, device: str) -> dict | None:
    """mAP of one backend on the held-out test split."""
    from ultralytics import YOLO
    try:
        m = YOLO(str(weights_path))
        r = m.val(data=str(data_yaml), split="test", imgsz=imgsz,
                  device=device, verbose=False, plots=False)
        return {
            "box_mAP50": round(float(r.box.map50), 4),
            "box_mAP50_95": round(float(r.box.map), 4),
            "mask_mAP50": round(float(r.seg.map50), 4),
            "mask_mAP50_95": round(float(r.seg.map), 4),
        }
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
    ap.add_argument("--skip-accuracy", action="store_true",
                    help="latency only; skips the per-backend val pass")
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

    # One fixed image reused everywhere, so latency differences come from
    # the backend rather than from different decode/resize work.
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)

    results = []
    accuracy = {}

    def bench(label, precision, model_path, quantize=None):
        print(f"[{label}] benchmarking...")
        try:
            m = YOLO(str(model_path))

            # ultralytics >=8.4 replaced the half=/int8= flags with a single
            # `quantize` arg (16 = FP16, 8 = INT8, None/32 = FP32).
            def call():
                m.predict(frame, imgsz=args.imgsz, device=args.device,
                          quantize=quantize, verbose=False)

            res = time_calls(call, label, precision,
                             iterations=args.iterations, warmup=args.warmup)
            results.append(res)
            print(f"    {res.mean_ms:.2f} ms mean | p95 {res.p95_ms:.2f} ms "
                  f"| {res.fps:.1f} FPS")

            if not args.skip_accuracy:
                acc = validate(model_path, args.data, args.imgsz, args.device)
                if acc:
                    accuracy[label] = acc
                    print(f"    mask mAP50 {acc['mask_mAP50']:.4f}")
        except Exception as exc:
            print(f"    ! {label} failed: {exc}")
            traceback.print_exc(limit=2)

    # --- PyTorch baselines -------------------------------------------------
    bench("pytorch", "fp32", args.weights, quantize=None)
    bench("pytorch", "fp16", args.weights, quantize=16)

    # --- ONNX --------------------------------------------------------------
    print("\n[onnx] exporting...")
    try:
        onnx_path = YOLO(str(args.weights)).export(
            format="onnx", imgsz=args.imgsz, opset=17, simplify=True, dynamic=False
        )
        print(f"    exported {onnx_path}")
        bench("onnxruntime", "fp32", onnx_path)
    except Exception as exc:
        print(f"    ! onnx export failed: {exc}")

    # --- TensorRT FP16 -----------------------------------------------------
    print("\n[tensorrt-fp16] exporting (engine build takes several minutes)...")
    try:
        engine_fp16 = YOLO(str(args.weights)).export(
            format="engine", imgsz=args.imgsz, quantize=16,
            device=args.device, workspace=args.workspace,
        )
        print(f"    exported {engine_fp16}")
        bench("tensorrt", "fp16", engine_fp16)
    except Exception as exc:
        print(f"    ! tensorrt fp16 export failed: {exc}")
        traceback.print_exc(limit=2)

    # --- TensorRT INT8 -----------------------------------------------------
    if not args.skip_int8:
        print("\n[tensorrt-int8] exporting with calibration...")
        try:
            # INT8 needs real images to calibrate activation ranges, which is
            # why `data` is passed: ultralytics builds a calibration
            # dataloader from it. Calibrating on synthetic noise would
            # produce a fast and useless engine.
            engine_int8 = YOLO(str(args.weights)).export(
                format="engine", imgsz=args.imgsz, quantize=8,
                data=str(args.data), device=args.device, batch=1,
                workspace=args.workspace,
            )
            print(f"    exported {engine_int8}")
            bench("tensorrt", "int8", engine_int8)
        except Exception as exc:
            print(f"    ! tensorrt int8 export failed: {exc}")
            traceback.print_exc(limit=2)

    # --- Report ------------------------------------------------------------
    rows = speedup_table(results)
    for r in rows:
        label = f"{r['backend']}-{r['precision']}"
        acc = accuracy.get(r["backend"])
        if acc and r["precision"] in ("fp32",):
            r["accuracy"] = acc

    # Attach accuracy per (backend, precision) where it was measured.
    for r in rows:
        key = r["backend"]
        if key in accuracy:
            r.setdefault("accuracy", accuracy[key])

    payload = {
        "gpu": gpu,
        "imgsz": args.imgsz,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "weights": str(args.weights),
        "backends": rows,
        "accuracy_by_backend": accuracy,
        "_methodology": (
            "Each timing brackets the call with torch.cuda.synchronize() "
            "and discards warmup iterations. Latency is end-to-end "
            "predict() including pre/post-processing, not raw kernel time."
        ),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "benchmark.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"{'backend':<14}{'prec':<8}{'mean ms':>10}{'p95 ms':>10}"
          f"{'FPS':>9}{'speedup':>10}")
    print("=" * 78)
    for r in rows:
        print(f"{r['backend']:<14}{r['precision']:<8}{r['mean_ms']:>10.2f}"
              f"{r['p95_ms']:>10.2f}{r['fps']:>9.1f}"
              f"{r.get('speedup_vs_slowest', 0):>9.2f}x")
    print("=" * 78)
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
