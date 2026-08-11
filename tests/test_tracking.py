"""Tests for sequence reconstruction and track-stability metrics.

The timestamp parsing test is not academic: LOCO names frames by
capture time (`1579163807.9130263.jpg`), and this machine runs a
comma-decimal locale. Locale-aware float conversion silently mis-orders
the frames, which would scramble the reconstructed video and make every
tracking number meaningless without raising an error.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse_perception.tracking import (  # noqa: E402
    parse_timestamp,
    sequence_fps,
    summarise_tracks,
)


class TestParseTimestamp:
    def test_parses_dotted_timestamp(self):
        got = parse_timestamp(Path("1579163807.9130263.jpg"))
        assert abs(got - 1579163807.9130263) < 1e-6

    def test_parses_comma_decimal_form(self):
        """Guards against a comma-decimal locale leaking into filenames."""
        got = parse_timestamp(Path("1579163807,9130263.jpg"))
        assert abs(got - 1579163807.9130263) < 1e-6

    def test_ordering_is_monotonic(self):
        names = ["1000736.6303.jpg", "1000736.9303.jpg", "1000737.1303.jpg"]
        vals = [parse_timestamp(Path(n)) for n in names]
        assert vals == sorted(vals)

    def test_non_numeric_name_does_not_raise(self):
        assert parse_timestamp(Path("frame_a.jpg")) == 0.0


class TestSequenceFps:
    def test_recovers_10hz(self):
        frames = [Path(f"{1000.0 + i * 0.1:.4f}.jpg") for i in range(20)]
        assert sequence_fps(frames) == pytest.approx(10.0, abs=0.2)

    def test_recovers_30hz(self):
        frames = [Path(f"{500.0 + i / 30.0:.6f}.jpg") for i in range(30)]
        assert sequence_fps(frames) == pytest.approx(30.0, abs=1.0)

    def test_single_frame_falls_back_to_default(self):
        assert sequence_fps([Path("1.0.jpg")], default=7.5) == 7.5

    def test_median_ignores_a_recording_pause(self):
        """One long gap in a recording must not drag the estimate down."""
        times = [1000.0 + i * 0.1 for i in range(10)]
        times += [t + 60.0 for t in times]          # a 60s pause mid-way
        frames = [Path(f"{t:.4f}.jpg") for t in sorted(times)]
        assert sequence_fps(frames) == pytest.approx(10.0, abs=0.5)


class TestSummariseTracks:
    def test_counts_ids_and_detections(self):
        s = summarise_tracks([[1, 2], [1, 2], [1], [1, 2], [1, 3]]).as_dict()
        assert s["frames"] == 5
        assert s["detections"] == 9
        assert s["unique_track_ids"] == 3

    def test_detects_fragmentation(self):
        """Track 2 vanishes in frame 3 and returns in frame 4 — one gap."""
        s = summarise_tracks([[1, 2], [1, 2], [1], [1, 2]]).as_dict()
        assert s["fragmentation_events"] == 1

    def test_continuous_tracks_have_no_fragmentation(self):
        s = summarise_tracks([[1, 2], [1, 2], [1, 2]]).as_dict()
        assert s["fragmentation_events"] == 0

    def test_flags_short_lived_tracks(self):
        s = summarise_tracks([[1, 9], [1], [1], [1]]).as_dict()
        assert s["short_lived_tracks"] == 1        # id 9 lived one frame
        assert s["short_lived_fraction"] == pytest.approx(0.5)

    def test_longest_track(self):
        s = summarise_tracks([[1], [1], [1], [2]]).as_dict()
        assert s["longest_track_frames"] == 3

    def test_empty_input_is_safe(self):
        s = summarise_tracks([]).as_dict()
        assert s["frames"] == 0 and s["unique_track_ids"] == 0

    def test_frames_with_no_detections(self):
        s = summarise_tracks([[], [], []]).as_dict()
        assert s["frames"] == 3 and s["detections"] == 0

    def test_reports_proxy_disclaimer(self):
        """These numbers must never be presented as MOTA/IDF1."""
        assert "not MOTA" in summarise_tracks([[1]]).as_dict()["_note"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
