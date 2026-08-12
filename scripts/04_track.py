"""Run the fine-tuned segmentation model with ByteTrack over a LOCO sequence.

Each LOCO capture folder is one continuous recording, so sorting it by
frame timestamp reconstructs the original video and gives a real
multi-object tracking scenario rather than a synthetic one.

Outputs an annotated MP4 plus track-stability statistics.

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
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--conf", type=float, default=0.35)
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

    model = YOLO(str(args.weights))
    names = model.names

    first = cv2.imread(str(frames[0]))
    if first is None:
        print(f"Could not read {frames[0]}")
        return 1
    h, w = first.shape[:2]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    per_frame_ids: list[list[int]] = []

    for i, frame_path in enumerate(frames):
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue

        # persist=True carries tracker state across calls, which is what
        # makes IDs stable from one frame to the next.
        results = model.track(
            frame,
            persist=True,
            tracker=args.tracker,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
        r = results[0]

        ids: list[int] = []
        if r.boxes is not None and r.boxes.id is not None:
            ids = [int(v) for v in r.boxes.id.tolist()]
        per_frame_ids.append(ids)

        annotated = r.plot(line_width=2)
        cv2.putText(annotated, f"frame {i+1}/{len(frames)}  tracks {len(ids)}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(annotated)

        if (i + 1) % 20 == 0 or i + 1 == len(frames):
            print(f"\r  tracked {i+1}/{len(frames)}", end="", flush=True)
    print()

    writer.release()
    print(f"Wrote {args.out}")

    stats = summarise_tracks(per_frame_ids)
    payload = {
        "sequence": str(seq_dir),
        "tracker": args.tracker,
        "conf": args.conf,
        "fps_from_timestamps": fps,
        "classes": names,
        "stats": stats.as_dict(),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out_json = REPORTS / "tracking_stats.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(stats.as_dict(), indent=2))
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
