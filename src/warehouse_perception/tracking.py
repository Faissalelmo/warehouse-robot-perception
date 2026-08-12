"""Sequence handling and track-quality measurement for ByteTrack runs.

LOCO is distributed as still images, but each capture folder holds the
consecutive frames of one Kinect/RealSense recording, named by capture
timestamp. Sorting a folder by that timestamp reconstructs the original
video, which is what makes a genuine tracking evaluation possible.

LOCO carries no ground-truth track IDs, so true MOTA/IDF1 cannot be
computed here. What this module measures instead are *stability proxies*
derived from the predicted tracks — fragmentation, track lifetime, and
per-frame ID churn. They are reported as proxies, never as MOTA.
"""

from __future__ import annotations

import statistics as st
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


def parse_timestamp(path: Path) -> float:
    """Frame timestamp from a LOCO filename, locale-independently.

    Names look like `1579163807.9130263.jpg`; `Path.stem` leaves
    `1579163807.9130263`. Parsing must not go through locale-aware
    conversion, or a comma-decimal locale silently mis-orders frames.
    """
    stem = path.stem.replace(",", ".")
    try:
        return float(stem)
    except ValueError:
        # Fall back to any leading digit run, else sort by name.
        digits = ""
        for ch in stem:
            if ch.isdigit() or (ch == "." and "." not in digits):
                digits += ch
            else:
                break
        return float(digits) if digits else 0.0


def load_sequence(folder: Path) -> list[Path]:
    """Frames of one capture session, in true temporal order."""
    frames = [p for p in folder.iterdir()
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    return sorted(frames, key=parse_timestamp)


def sequence_fps(frames: list[Path], default: float = 10.0) -> float:
    """Capture rate implied by the frame timestamps.

    The median gap is used rather than the mean so a single long pause in
    the recording does not drag the estimate down.
    """
    if len(frames) < 2:
        return default
    times = [parse_timestamp(f) for f in frames]
    deltas = [b - a for a, b in zip(times, times[1:]) if 0 < (b - a) < 10]
    if not deltas:
        return default
    median = st.median(deltas)
    return round(1.0 / median, 2) if median > 0 else default


@dataclass
class TrackStats:
    """Stability proxies for one tracked sequence.

    `detections` counts every box the detector produced, while
    `tracked_detections` counts only those the tracker managed to attach
    an ID to. Keeping them separate matters: conflating the two hides a
    tracker that is silently dropping most of its input, which is exactly
    the failure this project hit with ByteTrack under camera motion.
    """

    frames: int = 0
    detections: int = 0              # raw boxes from the detector
    tracked_detections: int = 0      # boxes that received a track ID
    unique_track_ids: int = 0
    mean_track_length: float = 0.0
    median_track_length: float = 0.0
    longest_track: int = 0
    short_lived_tracks: int = 0      # alive <= 2 frames: likely spurious
    fragmentation_events: int = 0    # track disappears then returns
    mean_ids_per_frame: float = 0.0

    @property
    def id_coverage(self) -> float:
        return self.tracked_detections / self.detections if self.detections else 0.0

    def as_dict(self) -> dict:
        return {
            "frames": self.frames,
            "detections": self.detections,
            "tracked_detections": self.tracked_detections,
            "id_coverage": round(self.id_coverage, 4),
            "unique_track_ids": self.unique_track_ids,
            "mean_track_length_frames": round(self.mean_track_length, 2),
            "median_track_length_frames": round(self.median_track_length, 2),
            "longest_track_frames": self.longest_track,
            "short_lived_tracks": self.short_lived_tracks,
            "short_lived_fraction": (
                round(self.short_lived_tracks / self.unique_track_ids, 4)
                if self.unique_track_ids else 0.0
            ),
            "fragmentation_events": self.fragmentation_events,
            "mean_ids_per_frame": round(self.mean_ids_per_frame, 2),
            "_note": (
                "LOCO has no ground-truth track IDs; these are stability "
                "proxies computed from predicted tracks, not MOTA/IDF1."
            ),
        }


def summarise_tracks(
    per_frame_ids: list[list[int]],
    per_frame_boxes: list[int] | None = None,
) -> TrackStats:
    """Turn per-frame track-ID lists into stability proxies.

    `per_frame_boxes` is the raw detection count per frame. When omitted,
    detections fall back to the ID count, which makes coverage read as
    100% — accurate only if every box really was tracked.
    """
    stats = TrackStats()
    stats.frames = len(per_frame_ids)
    stats.tracked_detections = sum(len(ids) for ids in per_frame_ids)
    stats.detections = (
        sum(per_frame_boxes) if per_frame_boxes is not None
        else stats.tracked_detections
    )

    seen_frames: dict[int, list[int]] = defaultdict(list)
    for frame_idx, ids in enumerate(per_frame_ids):
        for tid in ids:
            seen_frames[tid].append(frame_idx)

    if not seen_frames:
        return stats

    lengths = []
    for tid, frames in seen_frames.items():
        lengths.append(len(frames))
        # A gap in a track's frame list means it was lost then re-acquired.
        gaps = sum(1 for a, b in zip(frames, frames[1:]) if b - a > 1)
        stats.fragmentation_events += gaps

    stats.unique_track_ids = len(seen_frames)
    stats.mean_track_length = st.mean(lengths)
    stats.median_track_length = st.median(lengths)
    stats.longest_track = max(lengths)
    stats.short_lived_tracks = sum(1 for n in lengths if n <= 2)
    stats.mean_ids_per_frame = (
        stats.tracked_detections / stats.frames if stats.frames else 0.0
    )
    return stats
