"""Turn raw LOCO into a training-ready YOLO segmentation dataset.

Pipeline stages:
  1. parse + integrity-check the COCO annotations
  2. deterministic train/val/test split (hash-based, stable across runs)
  3. SAM-assisted promotion of every bounding box to an instance mask,
     with geometric QC gates and box fallback on rejection
  4. emit YOLO-seg labels, the dataset yaml, and a QC report

Run:
    python scripts/02_build_dataset.py --limit 0        # full dataset
    python scripts/02_build_dataset.py --limit 200      # quick smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from warehouse_perception.annotation import (  # noqa: E402
    QCStats,
    annotate_image,
    write_label_file,
    xywh_to_xyxy,
)
from warehouse_perception.coco import load_samples, split_samples  # noqa: E402

RAW_IMAGES = REPO_ROOT / "data" / "raw" / "loco"
RAW_ANNOTATIONS = REPO_ROOT / "data" / "raw" / "loco-annotations"
OUT = REPO_ROOT / "data" / "processed" / "loco-seg"
REPORTS = REPO_ROOT / "reports"


def output_stem(sample) -> str:
    """Flatten a nested source path into a unique, readable filename stem.

    LOCO names images by capture timestamp inside per-subset/per-camera
    folders. Copying them into one flat split directory on the bare name
    risks two subsets colliding, so the subset and camera are folded into
    the stem.
    """
    parts = [p for p in sample.file_path.parts[-4:-1] if p not in ("color",)]
    prefix = "_".join(parts[-2:]) if parts else "loco"
    return f"{prefix}_{sample.file_path.stem}"


def link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink the image into the split dir, copying if that's not possible.

    Hardlinks keep a second copy of a 700 MB image set off the disk.
    """
    if dst.exists():
        return
    try:
        dst.hardlink_to(src)
    except (OSError, AttributeError):
        import shutil
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sam-model", default="mobile_sam.pt",
                    help="ultralytics SAM checkpoint (mobile_sam.pt | sam_b.pt)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap images processed (0 = all); useful for smoke tests")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    print("=" * 70)
    print("Stage 1/4  parsing LOCO annotations")
    print("=" * 70)
    samples, class_names, integrity = load_samples(RAW_IMAGES, RAW_ANNOTATIONS)
    print(json.dumps({k: v for k, v in integrity.items() if k != "categories"},
                     indent=2))
    print(f"classes: {class_names}")
    if not samples:
        print("No usable samples — aborting.")
        return 1

    print()
    print("=" * 70)
    print("Stage 2/4  splitting")
    print("=" * 70)
    splits = split_samples(samples)
    for name, items in splits.items():
        objs = sum(s.num_objects for s in items)
        print(f"  {name:5s} {len(items):5d} images  {objs:7d} objects")

    if args.limit:
        for name in splits:
            keep = max(1, int(args.limit * len(splits[name]) / len(samples)))
            splits[name] = splits[name][:keep]
        print(f"  (limited to ~{args.limit} images for a smoke test)")

    print()
    print("=" * 70)
    print(f"Stage 3/4  SAM-assisted mask generation ({args.sam_model})")
    print("=" * 70)
    from ultralytics import SAM

    sam = SAM(args.sam_model)
    cls_to_id = {name: i for i, name in enumerate(class_names)}
    stats = QCStats()
    started = time.time()

    total = sum(len(v) for v in splits.values())
    done = 0

    for split_name, items in splits.items():
        img_dir = args.out / "images" / split_name
        lbl_dir = args.out / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for s in items:
            boxes_xyxy = [xywh_to_xyxy(b) for b in s.boxes_xywh]
            rows = annotate_image(
                sam,
                str(s.file_path),
                boxes_xyxy,
                s.class_names,
                s.width,
                s.height,
                stats,
                device=args.device,
            )

            stem = output_stem(s)
            link_or_copy(s.file_path, img_dir / f"{stem}{s.file_path.suffix}")
            write_label_file(
                lbl_dir / f"{stem}.txt",
                [(cls_to_id[name], poly) for name, poly in rows],
            )

            done += 1
            if done % 25 == 0 or done == total:
                rate = done / max(time.time() - started, 1e-6)
                eta = (total - done) / max(rate, 1e-6)
                print(f"\r  {done}/{total} images  {rate:5.1f} img/s  "
                      f"ETA {eta/60:5.1f} min  "
                      f"accept {stats.acceptance_rate:6.1%}",
                      end="", flush=True)
    print()

    elapsed = time.time() - started
    print()
    print("=" * 70)
    print("Stage 4/4  writing dataset yaml + QC report")
    print("=" * 70)

    data_yaml = {
        "path": str(args.out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(class_names)},
    }
    yaml_path = args.out / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False),
                         encoding="utf-8")
    print(f"  wrote {yaml_path}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    report = {
        "integrity": {k: v for k, v in integrity.items() if k != "categories"},
        "classes": class_names,
        "splits": {k: {"images": len(v),
                       "objects": sum(s.num_objects for s in v)}
                   for k, v in splits.items()},
        "sam_model": args.sam_model,
        "annotation_qc": stats.as_dict(),
        "elapsed_seconds": round(elapsed, 1),
        "images_per_second": round(done / elapsed, 2) if elapsed else None,
    }
    report_path = REPORTS / "annotation_qc.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  wrote {report_path}")

    print()
    print(f"  boxes processed     {stats.boxes}")
    print(f"  masks accepted      {stats.accepted}  ({stats.acceptance_rate:.1%})")
    print(f"  fell back to box    {stats.fell_back_to_box}")
    print(f"    rejected empty      {stats.rejected_empty}")
    print(f"    rejected underfill  {stats.rejected_underfill}")
    print(f"    rejected spill      {stats.rejected_spill}")
    print(f"    rejected degenerate {stats.rejected_degenerate}")
    print(f"  elapsed             {elapsed/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
