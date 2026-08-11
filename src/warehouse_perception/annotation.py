"""SAM-assisted annotation: promote COCO bounding boxes to instance masks.

LOCO ships bounding boxes only. Rather than hand-labelling 150k+ polygons,
this module runs the standard modern labelling shortcut: prompt a
Segment Anything model with each ground-truth box and keep the mask it
returns, then gate the result on geometric sanity checks so bad masks are
rejected instead of silently poisoning the training set.

The expensive part of SAM is the image encoder, so every box in an image is
prompted in a single batched call — the encoder runs once per image, not
once per object.

Rejected boxes are not dropped from the dataset; they fall back to their
rectangular box converted to a 4-point polygon. That keeps recall intact
and confines the damage of a bad mask to "no better than a box".
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterable, Sequence

import cv2
import numpy as np

# Geometric acceptance gates for a SAM mask given its prompting box.
MIN_BOX_FILL = 0.10   # mask must cover >=10% of its box (rejects near-empty)
MAX_BOX_SPILL = 1.30  # mask may exceed box area by <=30% (rejects runaway)
MIN_MASK_PIXELS = 24  # absolute floor, guards degenerate tiny instances
POLY_EPSILON_FRAC = 0.004  # Douglas-Peucker tolerance as fraction of perimeter
MIN_POLY_POINTS = 3


@dataclass
class QCStats:
    """Counters describing how an annotation run went."""

    images: int = 0
    boxes: int = 0
    accepted: int = 0
    rejected_empty: int = 0
    rejected_underfill: int = 0
    rejected_spill: int = 0
    rejected_degenerate: int = 0
    fell_back_to_box: int = 0
    per_class_accepted: dict = field(default_factory=dict)
    per_class_total: dict = field(default_factory=dict)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.boxes if self.boxes else 0.0

    def record(self, cls_name: str, ok: bool) -> None:
        self.per_class_total[cls_name] = self.per_class_total.get(cls_name, 0) + 1
        if ok:
            self.per_class_accepted[cls_name] = (
                self.per_class_accepted.get(cls_name, 0) + 1
            )

    def as_dict(self) -> dict:
        d = asdict(self)
        d["acceptance_rate"] = round(self.acceptance_rate, 4)
        d["per_class_acceptance_rate"] = {
            k: round(self.per_class_accepted.get(k, 0) / v, 4)
            for k, v in sorted(self.per_class_total.items())
        }
        return d


def xywh_to_xyxy(box: Sequence[float]) -> list[float]:
    x, y, w, h = box
    return [x, y, x + w, y + h]


def clip_box(box: Sequence[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = box
    return [
        max(0.0, min(float(x1), width - 1.0)),
        max(0.0, min(float(y1), height - 1.0)),
        max(0.0, min(float(x2), width - 1.0)),
        max(0.0, min(float(y2), height - 1.0)),
    ]


def mask_to_polygon(mask: np.ndarray) -> np.ndarray | None:
    """Largest external contour of `mask`, simplified. None if unusable.

    Only the largest component is kept: SAM occasionally returns speckle
    alongside the real object, and YOLO segmentation expects one polygon
    per instance.
    """
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < MIN_MASK_PIXELS:
        return None

    eps = POLY_EPSILON_FRAC * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)

    if len(approx) < MIN_POLY_POINTS:
        return None
    return approx.astype(np.float32)


def box_polygon(box: Sequence[float]) -> np.ndarray:
    """A box as a 4-point polygon — the fallback when SAM is rejected."""
    x1, y1, x2, y2 = box
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
    )


def normalise_polygon(poly: np.ndarray, width: int, height: int) -> list[float]:
    """Flatten to YOLO-seg's normalised `x1 y1 x2 y2 ...` layout."""
    out = poly.astype(np.float64).copy()
    out[:, 0] = np.clip(out[:, 0] / width, 0.0, 1.0)
    out[:, 1] = np.clip(out[:, 1] / height, 0.0, 1.0)
    return [round(float(v), 6) for v in out.reshape(-1)]


def vet_mask(
    mask: np.ndarray,
    box_xyxy: Sequence[float],
    stats: QCStats,
) -> np.ndarray | None:
    """Accept or reject a SAM mask for the box that prompted it.

    Returns the polygon on acceptance, None on rejection, and increments
    the matching rejection counter either way.
    """
    area = float((mask > 0).sum())
    if area < MIN_MASK_PIXELS:
        stats.rejected_empty += 1
        return None

    x1, y1, x2, y2 = box_xyxy
    box_area = max((x2 - x1) * (y2 - y1), 1.0)
    ratio = area / box_area

    if ratio < MIN_BOX_FILL:
        stats.rejected_underfill += 1
        return None
    if ratio > MAX_BOX_SPILL:
        stats.rejected_spill += 1
        return None

    poly = mask_to_polygon(mask)
    if poly is None:
        stats.rejected_degenerate += 1
        return None
    return poly


def annotate_image(
    sam_model,
    image_path: str,
    boxes_xyxy: list[list[float]],
    class_names: list[str],
    width: int,
    height: int,
    stats: QCStats,
    device: str = "cuda",
) -> list[tuple[str, list[float]]]:
    """Return `(class_name, normalised_polygon)` for every box in one image.

    All boxes are prompted in one call so the SAM image encoder runs once.
    """
    stats.images += 1
    stats.boxes += len(boxes_xyxy)
    if not boxes_xyxy:
        return []

    clipped = [clip_box(b, width, height) for b in boxes_xyxy]

    masks = None
    try:
        results = sam_model(image_path, bboxes=clipped, device=device, verbose=False)
        if results and results[0].masks is not None:
            masks = results[0].masks.data.cpu().numpy()
    except Exception as exc:  # a single bad image must not kill the run
        print(f"  ! SAM failed on {image_path}: {exc}")

    rows: list[tuple[str, list[float]]] = []
    for i, (box, cls_name) in enumerate(zip(clipped, class_names)):
        poly = None
        if masks is not None and i < len(masks):
            poly = vet_mask(masks[i], box, stats)

        if poly is None:
            poly = box_polygon(box)
            stats.fell_back_to_box += 1
            accepted = False
        else:
            stats.accepted += 1
            accepted = True

        stats.record(cls_name, accepted)
        rows.append((cls_name, normalise_polygon(poly, width, height)))

    return rows


def write_label_file(path, rows: Iterable[tuple[int, list[float]]]) -> None:
    """Write one YOLO-seg label file: `<class_id> x1 y1 x2 y2 ...` per line."""
    lines = [
        " ".join([str(cls_id)] + [f"{v:.6f}" for v in poly])
        for cls_id, poly in rows
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
