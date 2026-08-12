"""Track the fine-tuned segmentation model over a real LOCO sequence.

Each LOCO capture folder is one continuous recording, so sorting it by
frame timestamp reconstructs the original video and gives a real
multi-object tracking scenario rather than a synthetic one.

Both ByteTrack and BoT-SORT are run and compared. That is not
thoroughness for its own sake: LOCO is filmed from a camera mounted on a
moving vehicle, and ByteTrack associates purely on Kalman-predicted IoU,
so ego-motion between frames shifts every box and breaks association.
BoT-SORT adds global motion compensation, which estimates and cancels
that camera movement before matching. The measured gap is large, so the
comparison is reported rather than quietly picking the winner.

Outputs an annotated MP4 for the better tracker plus statistics for both.

Run:
    python scripts/04_track.py --auto            # pick the longest sequence
    python scripts/04_track.py --sequence <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from warehouse_perception.tracking import (  # noqa: E402
    load_sequence,
    sequence_fps,
    summarise_tracks,
)

RAW_IMAGES = REPO_ROOT / "data" / "raw" / "loco" / "dataset"
DEFAULT_WEIGHTS = (REPO_ROOT / "runs" / "segment" / "yolo11s-seg-loco"
                   / "weights" / "best.pt")
REPORTS = REPO_ROOT / "reports"
OUT_DIR = REPO_ROOT / "outputs"
CONFIGS = REPO_ROOT / "configs"

# The variants below are the outcome of a sweep, not guesses. Only
# match_thresh moved the needle: raising it from 0.8 to 0.95 lifted ID
# coverage from 24.6% to 33.9% and mean track length from 2.30 to 3.70
# frames. track_buffer (30 -> 90) and new_track_thresh (0.25 -> 0.1) both
# changed nothing measurable and are therefore left alone.
#
# The no-GMC variant is kept deliberately as an ablation. It is not a
# candidate for use; it exists to show that global motion compensation is
# doing real work on this footage rather than being cargo-culted in.
TRACKER_VARIANTS: dict[str, dict] = {
    "bytetrack": {"_base": "bytetrack.yaml"},
    "botsort": {"_base": "botsort.yaml"},
    "botsort_tuned": {"_base": "botsort.yaml", "match_thresh": 0.95},
    "botsort_tuned_noGMC": {"_base": "botsort.yaml", "match_thresh": 0.95,
                            "gmc_method": "none"},
}
ABLATION_ONLY = {"botsort_tuned_noGMC"}


def build_tracker_configs(out_dir: Path) -> dict[str, Path]:
    """Materialise each variant as a yaml next to the repo's configs."""
    import yaml
    from ultralytics.utils import ROOT as ULTRA_ROOT

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, spec in TRACKER_VARIANTS.items():
        spec = dict(spec)
        base_name = spec.pop("_base")
        base = yaml.safe_load(
            (ULTRA_ROOT / "cfg" / "trackers" / base_name).read_text()
        )
        base.update(spec)
        p = out_dir / f"{name}.yaml"
        p.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
        paths[name] = p
    return paths

# Distinct per-class colours (BGR) for the overlay.
PALETTE = [
    (255, 170, 60),   # small_load_carrier
    (80, 200, 255),   # pallet
    (140, 255, 140),  # stillage
    (90, 90, 255),    # forklift
    (255, 130, 220),  # pallet_truck
]


def longest_sequence(root: Path) -> Path:
    """The capture folder with the most frames — the best tracking demo."""
    best, best_n = None, 0
    for folder in root.rglob("color"):
        if not folder.is_dir():
            continue
        n = sum(1 for p in folder.iterdir() if p.suffix.lower() == ".jpg")
        if n > best_n:
            best, best_n = folder, n
    if best is None:
        raise FileNotFoundError(f"No capture sequences found under {root}")
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--sequence", type=Path, default=None)
    ap.add_argument("--auto", action="store_true",
                    help="use the longest available capture sequence")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "tracking_demo.mp4")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="cap frames processed (0 = whole sequence)")
    args = ap.parse_args()

    if not args.weights.exists():
        print(f"Missing weights {args.weights} — run scripts/03_train.py first.")
        return 1

    seq_dir = args.sequence or (longest_sequence(RAW_IMAGES) if args.auto else None)
    if seq_dir is None:
        print("Pass --sequence <dir> or --auto")
        return 1

    frames = load_sequence(seq_dir)
    if not frames:
        print(f"No frames in {seq_dir}")
        return 1

    # FPS is derived from the full sequence before any cap, so a truncated
    # test run still reports the recording's true capture rate.
    fps = sequence_fps(frames)
    if args.max_frames:
        frames = frames[:args.max_frames]

    print(f"Sequence : {seq_dir}")
    print(f"Frames   : {len(frames)}")
    print(f"FPS      : {fps} (from frame timestamps)")

    from ultralytics import YOLO

    first = cv2.imread(str(frames[0]))
    if first is None:
        print(f"Could not read {frames[0]}")
        return 1
    h, w = first.shape[:2]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Detector-only baseline, measured once and shared as the denominator
    # for every tracker. This is necessary rather than tidy: on frames where
    # tracking succeeds, ultralytics *replaces* results.boxes with the
    # tracker's own output, so counting boxes from a track() call measures
    # the tracker, not the detector, and each tracker would report a
    # different "detection" count for identical input.
    print("\n[detector baseline]", flush=True)
    det_model = YOLO(str(args.weights))
    raw_per_frame: list[int] = []
    for i, frame_path in enumerate(frames):
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        r = det_model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                              device=args.device, verbose=False)[0]
        raw_per_frame.append(0 if r.boxes is None else len(r.boxes))
        if (i + 1) % 40 == 0 or i + 1 == len(frames):
            print(f"  {i+1}/{len(frames)}", flush=True)
    raw_total = sum(raw_per_frame)
    print(f"  raw detections {raw_total} "
          f"({raw_total / max(len(raw_per_frame), 1):.1f}/frame)", flush=True)

    names = None
    results_by_tracker: dict[str, dict] = {}
    tracker_paths = build_tracker_configs(CONFIGS / "trackers")

    for tracker_name, tracker in tracker_paths.items():
        print(f"\n[{tracker_name}]", flush=True)
        # A fresh model per tracker: persist=True keeps tracker state on the
        # instance, so reusing one would leak the previous tracker's tracks.
        model = YOLO(str(args.weights))
        names = model.names

        video_path = args.out.with_name(
            f"{args.out.stem}_{tracker_name}{args.out.suffix}"
        )
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )

        per_frame_ids: list[list[int]] = []
        per_frame_boxes: list[int] = []

        for i, frame_path in enumerate(frames):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue

            # persist=True carries tracker state across calls, which is what
            # makes IDs stable from one frame to the next.
            r = model.track(
                frame,
                persist=True,
                tracker=str(tracker),
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )[0]

            n_boxes = 0 if r.boxes is None else len(r.boxes)
            ids: list[int] = []
            if r.boxes is not None and r.boxes.id is not None:
                ids = [int(v) for v in r.boxes.id.tolist()]
            # Denominator comes from the detector-only pass, not from this
            # call, for the reason explained at the baseline above.
            per_frame_boxes.append(
                raw_per_frame[i] if i < len(raw_per_frame) else n_boxes
            )
            per_frame_ids.append(ids)

            annotated = r.plot(line_width=2)
            cv2.putText(
                annotated,
                f"{tracker_name}  frame {i+1}/{len(frames)}  "
                f"det {n_boxes}  tracked {len(ids)}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
            )
            writer.write(annotated)

            if (i + 1) % 40 == 0 or i + 1 == len(frames):
                print(f"  {i+1}/{len(frames)}", flush=True)

        writer.release()
        stats = summarise_tracks(per_frame_ids, per_frame_boxes)
        results_by_tracker[tracker_name] = {
            "config": str(tracker),
            "video": str(video_path),
            "ablation_only": tracker_name in ABLATION_ONLY,
            "stats": stats.as_dict(),
        }
        d = stats.as_dict()
        print(f"  detections {d['detections']}  tracked {d['tracked_detections']}"
              f"  coverage {d['id_coverage']:.1%}  ids {d['unique_track_ids']}"
              f"  frag {d['fragmentation_events']}", flush=True)

    # Higher ID coverage means fewer detections silently discarded by the
    # tracker, which is the property that matters for a robot that has to
    # keep reasoning about the same object across frames. The no-GMC run is
    # excluded from selection: it exists to quantify what motion
    # compensation contributes, not to compete.
    best = max(
        (t for t in results_by_tracker if t not in ABLATION_ONLY),
        key=lambda t: results_by_tracker[t]["stats"]["id_coverage"],
    )

    payload = {
        "sequence": str(seq_dir),
        "frames": len(frames),
        "conf": args.conf,
        "imgsz": args.imgsz,
        "fps_from_timestamps": fps,
        "classes": names,
        "detector_baseline": {
            "raw_detections": raw_total,
            "per_frame": round(raw_total / max(len(raw_per_frame), 1), 2),
            "_note": ("measured with predict(), not track(); ultralytics "
                      "overwrites results.boxes with tracker output when "
                      "tracking succeeds"),
        },
        "trackers": results_by_tracker,
        "selected": best,
        "selection_reason": (
            "highest id_coverage — the fraction of detections the tracker "
            "actually attached an ID to"
        ),
        "stats": results_by_tracker[best]["stats"],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out_json = REPORTS / "tracking_stats.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nselected: {best}")
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
