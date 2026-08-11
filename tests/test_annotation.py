"""Tests for the annotation QC gates and polygon conversion.

These are the functions that decide what ends up in the training set, so
a silent regression here corrupts the dataset without failing anything
loudly. All of them are pure and need no GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse_perception.annotation import (  # noqa: E402
    QCStats,
    box_polygon,
    clip_box,
    crop_window,
    mask_to_polygon,
    normalise_polygon,
    vet_mask,
    xywh_to_xyxy,
)


def solid_mask(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


class TestBoxConversion:
    def test_xywh_to_xyxy(self):
        assert xywh_to_xyxy([10, 20, 30, 40]) == [10, 20, 40, 60]

    def test_clip_box_stays_in_frame(self):
        assert clip_box([-5, -5, 200, 200], 100, 80) == [0.0, 0.0, 99.0, 79.0]

    def test_box_polygon_is_four_corners(self):
        poly = box_polygon([0, 0, 10, 20])
        assert poly.shape == (4, 2)
        assert poly[:, 0].max() == 10 and poly[:, 1].max() == 20


class TestCropWindow:
    def test_window_pads_around_box(self):
        # 30% padding on a 100-wide box adds 30px each side.
        x0, y0, x1, y1 = crop_window([100, 100, 200, 200], 1000, 1000)
        assert x0 == 70 and y0 == 70
        assert x1 == 231 and y1 == 231

    def test_window_clamped_to_image(self):
        x0, y0, x1, y1 = crop_window([0, 0, 50, 50], 40, 40)
        assert (x0, y0) == (0, 0)
        assert x1 <= 40 and y1 <= 40

    def test_padding_leaves_room_to_observe_spill(self):
        """The spill gate is only meaningful if the crop can contain a mask
        larger than its box — otherwise the gate could never fire."""
        box = [100, 100, 200, 200]
        x0, y0, x1, y1 = crop_window(box, 1000, 1000)
        box_area = 100 * 100
        crop_area = (x1 - x0) * (y1 - y0)
        assert crop_area / box_area > 1.30  # MAX_BOX_SPILL


class TestMaskToPolygon:
    def test_rectangle_yields_polygon(self):
        poly = mask_to_polygon(solid_mask(100, 100, 10, 60, 10, 60))
        assert poly is not None
        assert len(poly) >= 3

    def test_empty_mask_rejected(self):
        assert mask_to_polygon(np.zeros((50, 50), dtype=np.uint8)) is None

    def test_tiny_mask_rejected(self):
        # 2x2 blob is below MIN_MASK_PIXELS
        assert mask_to_polygon(solid_mask(50, 50, 0, 2, 0, 2)) is None

    def test_largest_component_wins(self):
        """SAM sometimes emits speckle beside the real object; only the
        dominant contour should survive."""
        m = solid_mask(200, 200, 10, 110, 10, 110)  # big blob
        m[180:186, 180:186] = 1                      # small speckle
        poly = mask_to_polygon(m)
        assert poly is not None
        # The returned contour must belong to the big blob, not the speckle.
        assert poly[:, 0].min() < 50 and poly[:, 1].min() < 50


class TestVetMask:
    def test_accepts_reasonable_mask(self):
        stats = QCStats()
        box = [0, 0, 100, 100]
        crop = solid_mask(140, 140, 10, 90, 10, 90)  # ~64% of box
        poly = vet_mask(crop, (0, 0), box, stats)
        assert poly is not None
        assert stats.rejected_underfill == 0

    def test_rejects_underfill(self):
        stats = QCStats()
        box = [0, 0, 100, 100]
        crop = solid_mask(140, 140, 0, 5, 0, 100)  # 500px = 5% of box
        assert vet_mask(crop, (0, 0), box, stats) is None
        assert stats.rejected_underfill == 1

    def test_rejects_spill(self):
        stats = QCStats()
        box = [0, 0, 50, 50]          # 2500 px
        crop = solid_mask(200, 200, 0, 100, 0, 100)  # 10000 px = 4x
        assert vet_mask(crop, (0, 0), box, stats) is None
        assert stats.rejected_spill == 1

    def test_rejects_empty(self):
        stats = QCStats()
        assert vet_mask(np.zeros((50, 50), np.uint8), (0, 0),
                        [0, 0, 40, 40], stats) is None
        assert stats.rejected_empty == 1

    def test_polygon_offset_back_to_image_coords(self):
        """A crop-local contour must be translated by the crop origin, or
        every mask lands in the wrong place."""
        stats = QCStats()
        crop = solid_mask(100, 100, 10, 90, 10, 90)
        poly = vet_mask(crop, (500, 300), [500, 300, 600, 400], stats)
        assert poly is not None
        assert poly[:, 0].min() >= 500
        assert poly[:, 1].min() >= 300


class TestNormalise:
    def test_normalises_and_flattens(self):
        poly = np.array([[0, 0], [100, 0], [100, 50]], dtype=np.float32)
        flat = normalise_polygon(poly, 200, 100)
        assert flat == [0.0, 0.0, 0.5, 0.0, 0.5, 0.5]

    def test_clamps_out_of_frame_points(self):
        poly = np.array([[-10, -10], [300, 300]], dtype=np.float32)
        flat = normalise_polygon(poly, 100, 100)
        assert all(0.0 <= v <= 1.0 for v in flat)


class TestQCStats:
    def test_merge_accumulates(self):
        a = QCStats(images=1, boxes=10, accepted=8, fell_back_to_box=2)
        a.record("pallet", True)
        b = QCStats(images=1, boxes=5, accepted=5)
        b.record("pallet", True)
        b.record("forklift", False)

        a.merge(b)
        assert a.images == 2 and a.boxes == 15 and a.accepted == 13
        assert a.per_class_total["pallet"] == 2
        assert a.per_class_total["forklift"] == 1
        # A class that was never accepted is absent from per_class_accepted
        # rather than stored as 0; the reported rate reads it with .get().
        assert a.per_class_accepted.get("forklift", 0) == 0
        assert a.as_dict()["per_class_acceptance_rate"]["forklift"] == 0.0

    def test_compact_roundtrip_preserves_counts(self):
        """The resume log stores compact dicts; a lossy roundtrip would
        silently corrupt the final report."""
        s = QCStats(images=1, boxes=7, accepted=5, rejected_spill=1,
                    rejected_empty=1, fell_back_to_box=2)
        s.record("stillage", True)
        back = QCStats.from_compact(s.compact())
        assert back.as_dict() == s.as_dict()

    def test_acceptance_rate_handles_zero_boxes(self):
        assert QCStats().acceptance_rate == 0.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
