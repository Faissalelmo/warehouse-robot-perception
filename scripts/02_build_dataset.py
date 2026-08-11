"""Turn raw LOCO into a training-ready YOLO segmentation dataset.

Pipeline stages:
  1. parse + integrity-check the COCO annotations
  2. deterministic train/val/test split (hash-based, stable across runs)
  3. SAM-assisted promotion of every bounding box to an instance mask,
     with geometric QC gates and box fallback on rejection
  4. emit YOLO-seg labels, the dataset yaml, and a QC report

The SAM pass takes hours on a laptop GPU, so it is **resumable**: each
image's QC result is appended to `reports/annotation_log.jsonl` as soon
as it is written. Re-running skips any image whose label file and log
entry both exist, and the final report is aggregated from the log rather
than from in-memory counters — so statistics stay complete and correct
across any number of interruptions.

Run:
    python -u scripts/02_build_dataset.py           # full dataset
    python -u scripts/02_build_dataset.py --limit 200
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
LOG_NAME = "annotation_log.jsonl"


def output_stem(sample) -> str:
    """Flatten a nested source path into a unique, readable filename stem.

    LOCO names images by capture timestamp inside per-subset/per-camera
    folders. Copying them into one flat split directory on the bare name
    risks two subsets colliding, so the subset and camera are folded in.
    """
    parts = [p for p in sample.file_path.parts[-4:-1] if p != "color"]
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


def load_log(path: Path) -> dict[str, dict]:
    """Read the resume log, tolerating a truncated final line.

    A run killed mid-write can leave a partial last record; that line is
    dropped rather than aborting the resume.
    """
    if not path.exists():
        return {}
    done: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "stem" in rec:
                done[rec["stem"]] = rec
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sam-model", default="mobile_sam.pt",
                    help="ultralytics SAM checkpoint (mobile_sam.pt | sam_b.pt)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap images processed (0 = all); useful for smoke tests")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--restart", action="store_true",
                    help="ignore the resume log and redo every image")
    args = ap.parse_args()

    REPORTS.mkdir(parents=True, exist_ok=True)
    log_path = REPORTS / LOG_NAME
    if args.restart:
        log_path.unlink(missing_ok=True)

    print("=" * 70, flush=True)
    print("Stage 1/4  parsing LOCO annotations", flush=True)
    print("=" * 70, flush=True)
    samples, class_names, integrity = load_samples(RAW_IMAGES, RAW_ANNOTATIONS)
    print(json.dumps({k: v for k, v in integrity.items() if k != "categories"},
                     indent=2), flush=True)
    print(f"classes: {class_names}", flush=True)
    if not samples:
        print("No usable samples — aborting.")
        return 1

    print(flush=True)
    print("=" * 70, flush=True)
    print("Stage 2/4  splitting", flush=True)
    print("=" * 70, flush=True)
    splits = split_samples(samples)
    for name, items in splits.items():
        objs = sum(s.num_objects for s in items)
        print(f"  {name:5s} {len(items):5d} images  {objs:7d} objects", flush=True)

    if args.limit:
        for name in splits:
            keep = max(1, int(args.limit * len(splits[name]) / len(samples)))
            splits[name] = splits[name][:keep]
        print(f"  (limited to ~{args.limit} images for a smoke test)", flush=True)

    done = load_log(log_path)
    total = sum(len(v) for v in splits.values())
    if done:
        print(f"  resume log holds {len(done)} completed images", flush=True)

    print(flush=True)
    print("=" * 70, flush=True)
    print(f"Stage 3/4  SAM-assisted mask generation ({args.sam_model})", flush=True)
    print("=" * 70, flush=True)
    from ultralytics import SAM

    sam = SAM(args.sam_model)
    cls_to_id = {name: i for i, name in enumerate(class_names)}
    started = time.time()
    processed = skipped = 0

    with open(log_path, "a", encoding="utf-8") as log:
        for split_name, items in splits.items():
            img_dir = args.out / "images" / split_name
            lbl_dir = args.out / "labels" / split_name
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            for s in items:
                stem = output_stem(s)
                label_path = lbl_dir / f"{stem}.txt"

                # Both the log entry and the label file must exist, or the
                # image is redone — a label without a log entry would leave
                # a hole in the statistics.
                if stem in done and label_path.exists():
                    skipped += 1
                    continue

                boxes_xyxy = [xywh_to_xyxy(b) for b in s.boxes_xywh]
                rows, img_stats = annotate_image(
                    sam,
                    str(s.file_path),
                    boxes_xyxy,
                    s.class_names,
                    s.width,
                    s.height,
                    device=args.device,
                )

                link_or_copy(s.file_path, img_dir / f"{stem}{s.file_path.suffix}")
                write_label_file(
                    label_path,
                    [(cls_to_id[name], poly) for name, poly in rows],
                )

                rec = {"stem": stem, "split": split_name, **img_stats.compact()}
                log.write(json.dumps(rec) + "\n")
                log.flush()   # survive a kill: never lose completed work

                processed += 1
                if processed % 25 == 0:
                    elapsed = time.time() - started
                    rate = processed / max(elapsed, 1e-6)
                    remaining = total - skipped - processed
                    print(f"  {processed + skipped}/{total}  "
                          f"{rate:5.2f} img/s  "
                          f"ETA {remaining / max(rate, 1e-6) / 60:6.1f} min",
                          flush=True)

    elapsed = time.time() - started
    print(f"  processed {processed}, skipped {skipped} "
          f"in {elapsed / 60:.1f} min", flush=True)

    print(flush=True)
    print("=" * 70, flush=True)
    print("Stage 4/4  writing dataset yaml + QC report", flush=True)
    print("=" * 70, flush=True)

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
    print(f"  wrote {yaml_path}", flush=True)

    # Aggregate from the log, not from in-memory counters, so the report is
    # complete even when most of the work happened in an earlier run.
    all_records = load_log(log_path)
    stats = QCStats()
    per_split: dict[str, dict[str, int]] = {}
    for rec in all_records.values():
        stats.merge(QCStats.from_compact(rec))
        sp = per_split.setdefault(rec.get("split", "?"),
                                  {"images": 0, "objects": 0})
        sp["images"] += 1
        sp["objects"] += rec.get("b", 0)

    report = {
        "integrity": {k: v for k, v in integrity.items() if k != "categories"},
        "classes": class_names,
        "splits": per_split,
        "sam_model": args.sam_model,
        "annotation_qc": stats.as_dict(),
        "elapsed_seconds": round(elapsed, 1),
        "images_per_second": round(processed / elapsed, 2) if elapsed else None,
        "_note": ("Aggregated from reports/annotation_log.jsonl; the run may "
                  "have spanned several resumed sessions."),
    }
    report_path = REPORTS / "annotation_qc.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  wrote {report_path}", flush=True)

    print(flush=True)
    print(f"  images annotated    {stats.images}", flush=True)
    print(f"  boxes processed     {stats.boxes}", flush=True)
    print(f"  masks accepted      {stats.accepted}  "
          f"({stats.acceptance_rate:.1%})", flush=True)
    print(f"  fell back to box    {stats.fell_back_to_box}", flush=True)
    print(f"    rejected empty      {stats.rejected_empty}", flush=True)
    print(f"    rejected underfill  {stats.rejected_underfill}", flush=True)
    print(f"    rejected spill      {stats.rejected_spill}", flush=True)
    print(f"    rejected degenerate {stats.rejected_degenerate}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
