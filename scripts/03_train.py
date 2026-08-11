"""Fine-tune YOLO11-seg on the SAM-annotated LOCO dataset.

Defaults are tuned for a 6 GB laptop GPU (RTX 4050): YOLO11s-seg at
640px with AMP fits in roughly 4.5 GB at batch 8. Raise --batch on a
larger card.

A full run takes hours on a laptop, so the script resumes by default: if
a previous run left a `last.pt` in the same run directory, training picks
up from that epoch instead of starting over. Pass --fresh to ignore it.

Run:
    python -u scripts/03_train.py --epochs 80
    python -u scripts/03_train.py --epochs 3 --batch 4   # smoke test
    python -u scripts/03_train.py --fresh                # ignore checkpoint
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = REPO_ROOT / "data" / "processed" / "loco-seg" / "data.yaml"
REPORTS = REPO_ROOT / "reports"


def preflight() -> bool:
    """Fail fast on a CPU-only torchvision.

    A CPU torchvision imports fine and trains fine — it only dies at the
    first validation pass, when NMS runs on GPU tensors. On this dataset
    that is several minutes in, and `pip list` still reports the CUDA
    version, so the cause is easy to misread. Exercising CUDA NMS up front
    turns a confusing late crash into an immediate, actionable message.
    """
    import torch
    import torchvision
    from torchvision.ops import nms

    if not torch.cuda.is_available():
        print("CUDA is not available to torch — training would fall back to CPU.")
        return False

    try:
        boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 11., 11.]], device="cuda")
        nms(boxes, torch.tensor([0.9, 0.8], device="cuda"), 0.5)
    except NotImplementedError:
        print("torchvision has no CUDA kernels — validation would crash at "
              "the first epoch boundary.")
        print(f"  torch       {torch.__version__}")
        print(f"  torchvision {torchvision.__version__} "
              f"(cuda={torchvision.version.cuda})")
        print("  fix: pip install --force-reinstall --no-deps torchvision "
              "--index-url https://download.pytorch.org/whl/cu126")
        return False

    print(f"preflight ok — torch {torch.__version__}, "
          f"torchvision {torchvision.__version__}, "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--data", type=Path, default=DATA_YAML)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="yolo11s-seg-loco")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any existing checkpoint and start over")
    args = ap.parse_args()

    if not args.data.exists():
        print(f"Missing {args.data} — run scripts/02_build_dataset.py first.")
        return 1

    if not preflight():
        return 1

    from ultralytics import YOLO

    project = REPO_ROOT / "runs" / "segment"
    last = project / args.name / "weights" / "last.pt"

    if last.exists() and not args.fresh:
        # Ultralytics restores optimizer state, epoch counter and the LR
        # schedule from the checkpoint, so this continues the same run
        # rather than fine-tuning the checkpoint as a fresh job.
        print(f"Resuming from {last}", flush=True)
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(args.model).train(
            data=str(args.data),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            name=args.name,
            patience=args.patience,
            project=str(project),
            exist_ok=True,
            amp=True,          # half precision — required to fit 6 GB
            cache=False,       # dataset is far larger than system RAM
            pretrained=True,
            seed=0,            # reproducible weights init / augmentation
            plots=True,
        )

    print("\nEvaluating best weights on the held-out test split...")
    best = REPO_ROOT / "runs" / "segment" / args.name / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(
        data=str(args.data),
        split="test",
        imgsz=args.imgsz,
        device=args.device,
        plots=True,
    )

    names = metrics.names
    summary = {
        "weights": str(best),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "box": {
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
        },
        "mask": {
            "mAP50": round(float(metrics.seg.map50), 4),
            "mAP50_95": round(float(metrics.seg.map), 4),
            "precision": round(float(metrics.seg.mp), 4),
            "recall": round(float(metrics.seg.mr), 4),
        },
        "per_class_mask_mAP50": {
            names[c]: round(float(v), 4)
            for c, v in zip(metrics.seg.ap_class_index, metrics.seg.ap50)
        },
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "training_metrics.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
