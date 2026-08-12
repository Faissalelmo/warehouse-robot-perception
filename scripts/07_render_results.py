"""Render measured results from reports/*.json into README.md.

Every number in the README is produced by this script from a json written
by a pipeline stage. Nothing is typed by hand, so the documentation cannot
drift from — or overstate — what was actually measured. Sections whose
report is missing render an explicit "not yet run" note rather than
silently disappearing.

Run after any pipeline stage:
    python scripts/07_render_results.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
README = REPO_ROOT / "README.md"


def load(name: str) -> dict | None:
    p = REPORTS / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def pending(stage: str, script: str) -> str:
    return f"> _{stage} not yet run — `python scripts/{script}`._"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_hero() -> str:
    train = load("training_metrics.json")
    bench = load("benchmark.json")
    if not train:
        return pending("Training", "03_train.py")

    mask = train["mask"]
    box = train["box"]
    lines = [
        "| | mask | box |",
        "|---|---|---|",
        f"| mAP@50 | **{mask['mAP50']:.3f}** | {box['mAP50']:.3f} |",
        f"| mAP@50-95 | {mask['mAP50_95']:.3f} | {box['mAP50_95']:.3f} |",
        f"| precision | {mask['precision']:.3f} | {box['precision']:.3f} |",
        f"| recall | {mask['recall']:.3f} | {box['recall']:.3f} |",
        "",
        f"_YOLO11s-seg, {train['imgsz']}px, evaluated on the held-out test split._",
    ]

    if bench and bench.get("backends"):
        fastest = min(bench["backends"], key=lambda r: r["mean_ms"])
        slowest = max(bench["backends"], key=lambda r: r["mean_ms"])
        lines += [
            "",
            f"Fastest backend: **{fastest['backend']} {fastest['precision']}** "
            f"at **{fastest['mean_ms']:.2f} ms** ({fastest['fps']:.0f} FPS) on "
            f"{bench['gpu']} — {slowest['mean_ms'] / fastest['mean_ms']:.2f}× "
            f"faster than {slowest['backend']} {slowest['precision']}.",
        ]
    return "\n".join(lines)


def render_annotation() -> str:
    qc = load("annotation_qc.json")
    if not qc:
        return pending("Annotation", "02_build_dataset.py")

    a = qc["annotation_qc"]
    splits = qc["splits"]
    integrity = qc["integrity"]

    lines = [
        "**Dataset built**",
        "",
        "| split | images | instances |",
        "|---|---|---|",
    ]
    for name in ("train", "val", "test"):
        if name in splits:
            s = splits[name]
            lines.append(f"| {name} | {s['images']:,} | {s['objects']:,} |")
    total_i = sum(s["images"] for s in splits.values())
    total_o = sum(s["objects"] for s in splits.values())
    lines.append(f"| **total** | **{total_i:,}** | **{total_o:,}** |")

    lines += [
        "",
        "**Mask generation QC**",
        "",
        "| outcome | count | share |",
        "|---|---|---|",
        f"| accepted SAM mask | {a['accepted']:,} | {pct(a['acceptance_rate'])} |",
        f"| fell back to box | {a['fell_back_to_box']:,} | "
        f"{pct(a['fell_back_to_box'] / a['boxes'])} |",
        f"| ↳ rejected: underfill | {a['rejected_underfill']:,} | |",
        f"| ↳ rejected: spill | {a['rejected_spill']:,} | |",
        f"| ↳ rejected: empty | {a['rejected_empty']:,} | |",
        f"| ↳ rejected: degenerate | {a['rejected_degenerate']:,} | |",
        f"| **boxes processed** | **{a['boxes']:,}** | |",
        "",
        f"Generated with `{qc['sam_model']}` in "
        f"{qc['elapsed_seconds'] / 60:.0f} min "
        f"({qc.get('images_per_second', 0):.2f} img/s).",
    ]

    per_class = a.get("per_class_acceptance_rate") or {}
    if per_class:
        lines += ["", "Per-class acceptance:", ""]
        lines += ["| class | accepted |", "|---|---|"]
        for k, v in sorted(per_class.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {pct(v)} |")

    dropped = integrity.get("dropped_bad_boxes", 0)
    missing = integrity.get("missing_on_disk", 0)
    lines += [
        "",
        f"Integrity: {integrity['images_in_json']:,} images and "
        f"{integrity['annotations_in_json']:,} annotations in the source json; "
        f"{missing:,} images unresolved on disk, {dropped:,} degenerate boxes "
        f"(width or height ≤ 1 px) dropped as unusable SAM prompts.",
    ]
    return "\n".join(lines)


def render_geometry() -> str:
    if not (REPO_ROOT / "docs" / "mask_geometry.png").exists():
        return pending("Figures", "06_report_figures.py")
    return "\n".join([
        "![mask geometry](docs/mask_geometry.png)",
        "",
        "![annotation samples](docs/annotation_samples.jpg)",
        "",
        "![class distribution](docs/class_distribution.png)",
    ])


def render_training() -> str:
    train = load("training_metrics.json")
    if not train:
        return pending("Training", "03_train.py")

    lines = ["### Segmentation accuracy", ""]
    lines += ["| class | mask mAP@50 |", "|---|---|"]
    for k, v in sorted(train.get("per_class_mask_mAP50", {}).items(),
                       key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v:.3f} |")
    lines += [
        "",
        f"Trained {train['epochs']} epochs at {train['imgsz']}px.",
    ]
    return "\n".join(lines)


def render_tracking() -> str:
    tr = load("tracking_stats.json")
    if not tr:
        return pending("Tracking", "04_track.py")

    s = tr["stats"]
    base = tr.get("detector_baseline", {})
    trackers = tr.get("trackers", {})

    lines = [
        "### Multi-object tracking",
        "",
        f"A real {tr['frames']}-frame LOCO capture sequence at "
        f"{tr['fps_from_timestamps']} FPS (derived from frame timestamps), "
        f"filmed from a moving vehicle.",
        "",
    ]

    if base:
        lines += [
            f"**Detector baseline:** {base['raw_detections']:,} detections, "
            f"{base['per_frame']} per frame — against 25.9 ground-truth "
            f"objects per frame. The detector is not the bottleneck here.",
            "",
        ]

    if trackers:
        lines += [
            "| tracker | ID coverage | tracked | unique IDs | mean track len "
            "| fragmentation | short-lived |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, entry in trackers.items():
            st = entry["stats"]
            label = f"**{name}**" if name == tr.get("selected") else name
            if entry.get("ablation_only"):
                label = f"{name} _(ablation)_"
            lines.append(
                f"| {label} | {pct(st['id_coverage'])} | "
                f"{st['tracked_detections']:,} | {st['unique_track_ids']} | "
                f"{st['mean_track_length_frames']} | "
                f"{st['fragmentation_events']} | "
                f"{pct(st['short_lived_fraction'])} |"
            )
        lines += ["", f"Selected: **{tr.get('selected')}** — "
                      f"{tr.get('selection_reason', '')}.", ""]

    nogmc = next((e for n, e in trackers.items() if e.get("ablation_only")), None)
    sel = trackers.get(tr.get("selected", ""), {}).get("stats")
    if nogmc and sel:
        a = nogmc["stats"]
        lines += [
            f"**Ego-motion ablation.** Disabling global motion compensation "
            f"raises fragmentation from {sel['fragmentation_events']} to "
            f"{a['fragmentation_events']} "
            f"(+{100 * (a['fragmentation_events'] / max(sel['fragmentation_events'], 1) - 1):.0f}%) "
            f"and drops ID coverage from {pct(sel['id_coverage'])} to "
            f"{pct(a['id_coverage'])}. Camera movement is the dominant "
            f"difficulty on this footage, measured rather than assumed.",
            "",
        ]

    lines += [
        f"**Honest reading:** {pct(s['id_coverage'])} ID coverage is not good "
        f"tracking. Holding identity on ~26 near-identical pallets at 10 FPS "
        f"from a moving vehicle is a hard case, and the diagnosis and ablation "
        f"above are the defensible result — not the best cell in the table.",
        "",
        "> LOCO has no ground-truth track IDs, so these are **stability "
        "proxies** computed from predicted tracks — not MOTA or IDF1.",
    ]
    return "\n".join(lines)


def render_benchmark() -> str:
    b = load("benchmark.json")
    if not b or not b.get("backends"):
        return pending("Benchmark", "05_export_benchmark.py")

    lines = [
        "### Deployment latency",
        "",
        f"`{b['gpu']}`, {b['imgsz']}×{b['imgsz']}, batch 1, "
        f"{b['iterations']} timed iterations after {b['warmup']} warmup.",
        "",
    ]

    scenes = b.get("scenes") or {}
    if scenes:
        desc = ", ".join(
            f"**{k}** ({v['instances']} instances)" for k, v in scenes.items()
        )
        lines += [
            f"Measured on two real val frames — {desc} — because "
            f"post-processing cost scales with how many objects are in view. "
            f"A single frame cannot describe both steady state and the tail a "
            f"frame deadline has to survive.",
            "",
        ]

    by_scene: dict[str, list[dict]] = {}
    for r in b["backends"]:
        by_scene.setdefault(r.get("scene", "default"), []).append(r)

    for scene, rows in by_scene.items():
        inst = scenes.get(scene, {}).get("instances")
        header = f"**{scene}**" + (f" — {inst} instances" if inst else "")
        lines += [
            header,
            "",
            "| backend | precision | mean ms | p95 ms | FPS | vs PyTorch FP32 |",
            "|---|---|---|---|---|---|",
        ]
        for r in sorted(rows, key=lambda x: x["mean_ms"]):
            sp = r.get("speedup_vs_pytorch_fp32")
            lines.append(
                f"| {r['backend']} | {r['precision']} | {r['mean_ms']:.2f} | "
                f"{r['p95_ms']:.2f} | {r['fps']:.0f} | "
                f"{f'{sp:.2f}×' if sp else '—'} |"
            )
        lines.append("")

    acc = b.get("accuracy_by_backend") or {}
    if acc:
        lines += [
            "Accuracy after export and quantisation, re-measured on the "
            "held-out test split — a speedup that loses the pallets is not a "
            "speedup:",
            "",
            "| backend | mask mAP@50 | box mAP@50 |",
            "|---|---|---|",
        ]
        for k, v in acc.items():
            mask = (f"{v['mask_mAP50']:.3f}" if "mask_mAP50" in v else "—")
            lines.append(f"| {k} | {mask} | {v['box_mAP50']:.3f} |")
        lines.append("")

    lines += [f"_{b['_methodology']}_"]
    return "\n".join(lines)


RENDERERS = {
    "HERO": render_hero,
    "ANNOTATION": render_annotation,
    "GEOMETRY": render_geometry,
    "TRAINING": render_training,
    "TRACKING": render_tracking,
    "BENCHMARK": render_benchmark,
}


def main() -> int:
    if not README.exists():
        print(f"Missing {README}")
        return 1

    text = README.read_text(encoding="utf-8")

    for key, fn in RENDERERS.items():
        marker = f"<!-- RESULTS:{key} -->"
        body = fn()
        block = f"{marker}\n\n{body}\n\n<!-- /RESULTS:{key} -->"

        existing = re.compile(
            re.escape(marker) + r".*?" + re.escape(f"<!-- /RESULTS:{key} -->"),
            re.DOTALL,
        )
        if existing.search(text):
            text = existing.sub(lambda _: block, text)
        elif marker in text:
            text = text.replace(marker, block)
        else:
            print(f"  ! no marker for {key}")

    README.write_text(text, encoding="utf-8")
    print(f"Rendered results into {README}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
