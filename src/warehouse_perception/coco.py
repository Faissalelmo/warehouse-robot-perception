"""Loading, validating and splitting the LOCO COCO annotations."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Sample:
    """One image plus its annotations, resolved to a real file on disk."""

    image_id: int
    file_path: Path
    width: int
    height: int
    boxes_xywh: list[list[float]]
    class_names: list[str]

    @property
    def num_objects(self) -> int:
        return len(self.boxes_xywh)


def find_annotation_file(root: Path) -> Path:
    """Locate the LOCO COCO json.

    The image archive and the annotations ship separately: images come from
    the TUM webdisk zip, annotations from the tum-fml/loco git repo under
    `rgb/`. This searches whichever tree it is pointed at.
    """
    preferred = ["loco-all-v1.json", "loco-all.json"]
    for name in preferred:
        hits = list(root.rglob(name))
        if hits:
            return hits[0]

    candidates = [
        p for p in root.rglob("*.json")
        if "loco" in p.name.lower() and p.stat().st_size > 1_000_000
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No LOCO annotation json found under {root}. "
            "Expected something like rgb/loco-all-v1.json"
        )
    return max(candidates, key=lambda p: p.stat().st_size)


def build_image_index(root: Path) -> dict[str, Path]:
    """Index images on disk under several keys of decreasing specificity.

    LOCO records both a bare `file_name` and a fuller `path` such as
    `/dataset/subset-4/2020-01-16_17/cam2/<ts>.jpg`. Indexing the last
    few path components as well as the bare name lets resolution prefer
    the most specific match, so two subsets sharing a filename cannot be
    silently confused with each other.
    """
    index: dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for p in root.rglob(ext):
            parts = p.parts
            for depth in (4, 3, 2):
                if len(parts) >= depth:
                    index.setdefault("/".join(parts[-depth:]), p)
            index.setdefault(p.name, p)
    return index


def resolve_image(
    file_name: str,
    index: dict[str, Path],
    path_hint: str | None = None,
) -> Path | None:
    """Resolve an annotation entry to a file, most specific key first."""
    for raw in (path_hint, file_name):
        if not raw:
            continue
        norm = raw.replace("\\", "/").lstrip("/")
        parts = [p for p in norm.split("/") if p]
        for depth in (4, 3, 2):
            if len(parts) >= depth:
                hit = index.get("/".join(parts[-depth:]))
                if hit:
                    return hit
    return index.get(file_name.replace("\\", "/").rsplit("/", 1)[-1])


def load_samples(
    images_root: Path,
    annotations_root: Path,
) -> tuple[list[Sample], list[str], dict]:
    """Read the LOCO annotations into `Sample`s.

    `images_root` is the extracted image archive, `annotations_root` the
    checkout of the tum-fml/loco repo holding the COCO json.

    Returns the samples, the sorted class-name list, and a dict of
    integrity findings (missing images, empty images, bad boxes).
    """
    ann_path = find_annotation_file(annotations_root)
    with open(ann_path, "r", encoding="utf-8") as fh:
        coco = json.load(fh)

    cat_by_id = {c["id"]: c["name"] for c in coco["categories"]}
    class_names = sorted(cat_by_id.values())

    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd", 0):
            continue
        anns_by_image[a["image_id"]].append(a)

    index = build_image_index(images_root)

    samples: list[Sample] = []
    report = {
        "annotation_file": str(ann_path),
        "images_in_json": len(coco["images"]),
        "annotations_in_json": len(coco["annotations"]),
        "missing_on_disk": 0,
        "no_annotations": 0,
        "dropped_bad_boxes": 0,
        "categories": cat_by_id,
    }

    for img in coco["images"]:
        path = resolve_image(img["file_name"], index, img.get("path"))
        if path is None:
            report["missing_on_disk"] += 1
            continue

        anns = anns_by_image.get(img["id"], [])
        if not anns:
            report["no_annotations"] += 1
            continue

        w, h = int(img["width"]), int(img["height"])
        boxes, names = [], []
        for a in anns:
            bw, bh = float(a["bbox"][2]), float(a["bbox"][3])
            if bw <= 1.0 or bh <= 1.0:  # degenerate box, unusable as a prompt
                report["dropped_bad_boxes"] += 1
                continue
            boxes.append([float(v) for v in a["bbox"]])
            names.append(cat_by_id[a["category_id"]])

        if boxes:
            samples.append(Sample(img["id"], path, w, h, boxes, names))
        else:
            report["no_annotations"] += 1

    report["usable_images"] = len(samples)
    report["usable_annotations"] = sum(s.num_objects for s in samples)
    return samples, class_names, report


def split_samples(
    samples: list[Sample],
    val_frac: float = 0.15,
    test_frac: float = 0.10,
    seed: str = "loco-v1",
) -> dict[str, list[Sample]]:
    """Deterministic hash-based train/val/test split.

    Hashing the image path (rather than shuffling with a RNG) keeps the
    split stable across runs and machines, so metrics stay comparable
    even if the sample list is regenerated.
    """
    buckets: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    val_cut = val_frac
    test_cut = val_frac + test_frac

    for s in samples:
        key = f"{seed}:{s.file_path.name}".encode()
        digest = hashlib.sha1(key).hexdigest()
        r = int(digest[:8], 16) / 0xFFFFFFFF

        if r < val_cut:
            buckets["val"].append(s)
        elif r < test_cut:
            buckets["test"].append(s)
        else:
            buckets["train"].append(s)

    return buckets
