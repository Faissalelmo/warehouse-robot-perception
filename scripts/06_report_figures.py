"""Generate the qualitative and statistical figures used in the README.

Produces:
    docs/annotation_samples.jpg   SAM masks drawn over real LOCO frames
    docs/class_distribution.png   instance counts per class and per split
    docs/mask_geometry.png        evidence the polygons are masks, not boxes

The mask-geometry plot exists because "we used SAM" is a claim, not
evidence. If the generated polygons were silently collapsing back to
their prompting boxes the fill-ratio histogram would spike at 1.0, and
the whole segmentation dataset would be worthless. The figure makes that
failure mode visible instead of hiding it.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "data" / "processed" / "loco-seg"
DOCS = REPO_ROOT / "docs"

PALETTE = [
    (255, 170, 60), (80, 200, 255), (140, 255, 140),
    (90, 90, 255), (255, 130, 220),
]


def read_labels(path: Path) -> list[tuple[int, np.ndarray]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        cls = int(parts[0])
        coords = np.array([float(v) for v in parts[1:]], dtype=np.float32)
        out.append((cls, coords.reshape(-1, 2)))
    return out


def polygon_fill_ratio(poly: np.ndarray) -> float:
    """Polygon area over its own bounding-box area. 1.0 means a rectangle."""
    x, y = poly[:, 0], poly[:, 1]
    bw, bh = x.max() - x.min(), y.max() - y.min()
    if bw <= 0 or bh <= 0:
        return 0.0
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return float(area / (bw * bh))


def draw_samples(dataset: Path, names: dict, out: Path, n: int = 6) -> None:
    img_dir = dataset / "images" / "val"
    lbl_dir = dataset / "labels" / "val"
    images = sorted(img_dir.glob("*.jpg"))
    if not images:
        print("  no val images, skipping sample figure")
        return

    rng = random.Random(7)
    # Prefer busy frames — an empty aisle proves nothing.
    scored = []
    for p in rng.sample(images, min(len(images), 120)):
        labels = read_labels(lbl_dir / f"{p.stem}.txt")
        if labels:
            scored.append((len(labels), p, labels))
    scored.sort(key=lambda t: -t[0])
    picks = scored[:n]
    if not picks:
        print("  no labelled val images, skipping sample figure")
        return

    tiles = []
    for _, path, labels in picks:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        overlay = img.copy()
        for cls, poly in labels:
            pts = (poly * np.array([w, h])).astype(np.int32)
            colour = PALETTE[cls % len(PALETTE)]
            cv2.fillPoly(overlay, [pts], colour)
            cv2.polylines(img, [pts], True, colour, 2)
        img = cv2.addWeighted(overlay, 0.40, img, 0.60, 0)

        for cls, poly in labels:
            pts = (poly * np.array([w, h])).astype(np.int32)
            x, y = pts[:, 0].min(), pts[:, 1].min()
            cv2.putText(img, names[cls], (int(x), max(int(y) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        PALETTE[cls % len(PALETTE)], 2)

        tiles.append(cv2.resize(img, (640, 400)))

    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)]
    if rows:
        grid = np.vstack(rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"  wrote {out}")


def plot_distribution(dataset: Path, names: dict, out: Path) -> None:
    counts: dict[str, Counter] = defaultdict(Counter)
    for split in ("train", "val", "test"):
        for lbl in (dataset / "labels" / split).glob("*.txt"):
            for cls, _ in read_labels(lbl):
                counts[split][names[cls]] += 1

    classes = [names[i] for i in sorted(names)]
    splits = ["train", "val", "test"]
    x = np.arange(len(classes))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, split in enumerate(splits):
        vals = [counts[split][c] for c in classes]
        ax.bar(x + (i - 1) * width, vals, width, label=split)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in classes])
    ax.set_ylabel("instances")
    ax.set_title("LOCO instance distribution by class and split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  wrote {out}")

    total = sum(sum(c.values()) for c in counts.values())
    print(f"  total instances: {total}")


def plot_geometry(dataset: Path, out: Path) -> None:
    ratios, verts = [], []
    for split in ("train", "val", "test"):
        for lbl in (dataset / "labels" / split).glob("*.txt"):
            for _, poly in read_labels(lbl):
                ratios.append(polygon_fill_ratio(poly))
                verts.append(len(poly))
    if not ratios:
        print("  no labels, skipping geometry figure")
        return

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))

    a1.hist(ratios, bins=50, color="#3b82f6", edgecolor="white", linewidth=0.4)
    a1.axvline(1.0, color="#ef4444", linestyle="--", linewidth=1.5,
               label="rectangle (fill = 1.0)")
    a1.set_xlabel("polygon area / its own bbox area")
    a1.set_ylabel("instances")
    a1.set_title("Masks are not boxes")
    a1.legend()
    a1.grid(alpha=0.3)

    a2.hist(verts, bins=range(0, 60, 2), color="#10b981",
            edgecolor="white", linewidth=0.4)
    a2.set_xlabel("polygon vertices")
    a2.set_ylabel("instances")
    a2.set_title("Contour complexity")
    a2.grid(alpha=0.3)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  wrote {out}")
    print(f"  median fill ratio {np.median(ratios):.3f}, "
          f"median vertices {int(np.median(verts))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=DOCS)
    args = ap.parse_args()

    yaml_path = args.dataset / "data.yaml"
    if not yaml_path.exists():
        print(f"Missing {yaml_path} — run scripts/02_build_dataset.py first.")
        return 1

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = {int(k): v for k, v in cfg["names"].items()}

    print("Generating figures...")
    draw_samples(args.dataset, names, args.out / "annotation_samples.jpg")
    plot_distribution(args.dataset, names, args.out / "class_distribution.png")
    plot_geometry(args.dataset, args.out / "mask_geometry.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
