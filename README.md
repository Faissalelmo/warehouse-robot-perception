# Warehouse Robot Perception

Instance segmentation, multi-object tracking and edge-optimised deployment for
intralogistics robots — trained on [LOCO](https://github.com/tum-fml/loco),
a real warehouse dataset of 5,097 annotated frames captured on Kinect and
RealSense cameras across five logistics sites.

The model detects and segments the five object classes a warehouse robot has to
reason about to move safely and pick reliably: **pallets, small load carriers,
stillages, forklifts and pallet trucks**.

<!-- RESULTS:HERO -->

| | mask | box |
|---|---|---|
| mAP@50 | **0.571** | 0.657 |
| mAP@50-95 | 0.307 | 0.404 |
| precision | 0.689 | 0.725 |
| recall | 0.530 | 0.593 |

_YOLO11s-seg, 640px, evaluated on the held-out test split with ultralytics' default rectangular batching (`rect=True`)._

_The deployment benchmark below reports 0.5850 for the same weights because it forces `rect=False` (square letterbox) so PyTorch and the fixed-shape exported engines see identical preprocessing. Same model, different evaluation protocol — not a discrepancy._

Recommended deployment backend **tensorrt fp16** on `NVIDIA GeForce RTX 4050 Laptop GPU` — the fastest option that preserves accuracy: **15.2 ms** (66 FPS) on the typical frame (20 objects), 2.68× PyTorch FP32; **31.3 ms** (32 FPS) on the dense frame (272 objects), 1.86× PyTorch FP32.

<!-- /RESULTS:HERO -->

---

## Why this project exists

Most warehouse perception demos stop at "we ran YOLO on some boxes". Three
things separate a demo from something you could put on a robot, and this repo
does all three:

1. **The labels didn't exist.** LOCO ships bounding boxes only — its
   `segmentation` field is just the box rectangle replayed as a polygon
   (`isbbox: true`, and `area` equals `w × h` exactly). Training a segmentation
   model needed masks, so the pipeline generates them with SAM and then
   *verifies* they are really masks rather than boxes in disguise.
2. **Tracking needs time, not stills.** LOCO is distributed as loose images,
   but each capture folder is one continuous recording named by frame
   timestamp. Sorting by that timestamp reconstructs the original video and
   makes a genuine multi-object tracking evaluation possible — which then
   showed that off-the-shelf trackers discard most of the detector's output
   on ego-motion footage, a result quantified with an ablation rather than
   hidden behind a favourable metric.
3. **Latency is the deployment constraint.** A robot perception loop has a
   frame deadline. The model is exported to ONNX and TensorRT and benchmarked
   at FP32/FP16/INT8 with **accuracy re-measured at every precision**, because
   a 3× speedup that stops detecting pallets is not a speedup.

---

## Pipeline

```
LOCO images (733 MB)          LOCO COCO json (103 MB)
        │                              │
        └──────────────┬───────────────┘
                       ▼
        01  download + integrity check
                       ▼
        02  SAM-assisted annotation  ──►  QC gates ──►  reports/annotation_qc.json
              boxes ➜ instance masks       (accept / reject / box-fallback)
                       ▼
             YOLO-seg dataset (train/val/test)
                       ▼
        03  fine-tune YOLO11s-seg    ──►  reports/training_metrics.json
                       ▼
        04  tracking over real capture sequences
              detector-only baseline ──► shared denominator
              ByteTrack / BoT-SORT / tuned / no-GMC ablation
                                     ──►  reports/tracking_stats.json
                       ▼
        05  ONNX / TensorRT export + latency & accuracy benchmark
                                     ──►  reports/benchmark.json
```

---

## The annotation pipeline

The interesting engineering is here. Prompting SAM with a ground-truth box
usually produces a good mask, but "usually" is not a dataset. Every generated
mask passes geometric acceptance gates before it is written:

| Gate | Rejects |
|---|---|
| `area >= 24 px` | empty or collapsed masks |
| `mask_area / box_area >= 0.10` | SAM latching onto a small detail inside the box |
| `mask_area / box_area <= 1.30` | SAM bleeding out into the background |
| largest contour, `>= 3` vertices after simplification | speckle and degenerate polygons |

A rejected mask does **not** drop the instance — it falls back to the
rectangular box as a 4-point polygon. That keeps recall intact and bounds the
worst case at "no better than the original box" instead of losing the object.

Throughput comes from batching: SAM's image encoder is the expensive part, so
every box in a frame is prompted in a single call and the encoder runs once per
image rather than once per object.

<!-- RESULTS:ANNOTATION -->

**Dataset built**

| split | images | instances |
|---|---|---|
| train | 3,797 | 113,121 |
| val | 780 | 24,013 |
| test | 520 | 14,289 |
| **total** | **5,097** | **151,423** |

**Mask generation QC**

| outcome | count | share |
|---|---|---|
| accepted SAM mask | 148,785 | 98.3% |
| fell back to box | 2,638 | 1.7% |
| ↳ rejected: underfill | 861 | |
| ↳ rejected: spill | 904 | |
| ↳ rejected: empty | 643 | |
| ↳ rejected: degenerate | 103 | |
| **boxes processed** | **151,423** | |

Generated with `mobile_sam.pt` in 22 min (3.95 img/s).

Per-class acceptance:

| class | accepted |
|---|---|
| stillage | 99.7% |
| forklift | 99.5% |
| pallet_truck | 99.5% |
| small_load_carrier | 99.3% |
| pallet | 98.0% |

Integrity: 5,097 images and 151,428 annotations in the source json; 0 images unresolved on disk, 5 degenerate boxes (width or height ≤ 1 px) dropped as unusable SAM prompts.

<!-- /RESULTS:ANNOTATION -->

### Proving the masks are real

"We used SAM" is a claim. If the polygons had silently collapsed back to their
prompting boxes, every downstream metric would still look fine while the
segmentation dataset was worthless. So the pipeline measures polygon geometry
directly — the fill ratio (polygon area ÷ its own bounding-box area) spikes at
1.0 if masks are secretly rectangles.

The distribution below centres near 0.75 with a median of 24 vertices per
polygon: these are contours, not boxes. The one narrow spike sitting exactly on
1.0 — mirrored by the 4-vertex spike in the right-hand plot — is the box
fallback, and it contains 2,638 instances, matching the rejection count in the
QC table above. The two plots and the table are derived independently, so their
agreement is a consistency check on the whole pipeline rather than a
restatement of one number.

<!-- RESULTS:GEOMETRY -->

![mask geometry](docs/mask_geometry.png)

![annotation samples](docs/annotation_samples.jpg)

![class distribution](docs/class_distribution.png)

<!-- /RESULTS:GEOMETRY -->

---

## Results

<!-- RESULTS:TRAINING -->

### Segmentation accuracy

| class | mask mAP@50 |
|---|---|
| stillage | 0.720 |
| pallet_truck | 0.611 |
| forklift | 0.549 |
| small_load_carrier | 0.531 |
| pallet | 0.445 |

Trained 80 epochs at 640px.

<!-- /RESULTS:TRAINING -->

![tracking demo](docs/tracking_demo.gif)

_BoT-SORT (tuned) over a real LOCO capture sequence: instance masks with
persistent track IDs on pallets, small load carriers and a forklift, filmed
from a moving vehicle. The full per-tracker videos are regenerated by
`scripts/04_track.py` rather than committed — four variants at ~44 MB each do
not belong in a clone._

### How tracking is measured, and why it needed fixing

The headline tracking number here is **ID coverage**: the fraction of the
detector's boxes that the tracker actually attached an identity to. It exists
because the obvious metric lies.

Counting "detections" from a `track()` call measures the *tracker*, not the
detector — ultralytics replaces `results.boxes` with the tracker's own output on
every frame where tracking succeeds. The tell was two trackers reporting
different detection counts (1736 vs 2230) for byte-identical input, which is
impossible. The denominator now comes from a separate detector-only `predict()`
pass, shared across all trackers.

That correction changed the conclusion. The detector produces 25.6 boxes per
frame against 25.9 ground-truth objects per frame — it is not the weak link.
The trackers were discarding most of its output, and the original metric hid
that behind a number that looked like poor detection.

**Tuning was directed by a sweep, not by taste.** `match_thresh` is the only
parameter that moved anything (0.8 → 0.95: coverage 24.6% → 33.9%, mean track
length 2.30 → 3.70 frames on the sweep subset). `track_buffer` (30 → 90) and
`new_track_thresh` (0.25 → 0.1) produced no measurable change and were left at
their defaults rather than tuned for appearance.

**The no-GMC row is an ablation, not a competitor.** BoT-SORT's global motion
compensation estimates and cancels camera movement before association. Turning
it off isolates how much of the difficulty is genuinely ego-motion — the answer
is a lot, and it is measured below rather than asserted. That row is excluded
from tracker selection by design.

<!-- RESULTS:TRACKING -->

### Multi-object tracking

A real 195-frame LOCO capture sequence at 10.0 FPS (derived from frame timestamps), filmed from a moving vehicle.

**Detector baseline:** 4,984 detections, 25.56 per frame — against 25.9 ground-truth objects per frame. The detector is not the bottleneck here.

| tracker | ID coverage | tracked | unique IDs | mean track len | fragmentation | short-lived |
|---|---|---|---|---|---|---|
| bytetrack | 9.3% | 464 | 213 | 2.18 | 157 | 76.5% |
| botsort | 17.8% | 888 | 425 | 2.09 | 141 | 72.5% |
| **botsort_tuned** | 26.4% | 1,318 | 373 | 3.53 | 339 | 45.8% |
| botsort_tuned_noGMC _(ablation)_ | 22.6% | 1,126 | 167 | 6.74 | 554 | 31.1% |

Selected: **botsort_tuned** — highest id_coverage — the fraction of detections the tracker actually attached an ID to.

**Ego-motion ablation.** Disabling global motion compensation raises fragmentation from 339 to 554 (+63%) and drops ID coverage from 26.4% to 22.6%. Camera movement is the dominant difficulty on this footage, measured rather than assumed.

**Honest reading:** 26.4% ID coverage is not good tracking. Holding identity on ~26 near-identical pallets at 10 FPS from a moving vehicle is a hard case, and the diagnosis and ablation above are the defensible result — not the best cell in the table.

> LOCO has no ground-truth track IDs, so these are **stability proxies** computed from predicted tracks — not MOTA or IDF1.

<!-- /RESULTS:TRACKING -->

<!-- RESULTS:BENCHMARK -->

### Deployment latency

`NVIDIA GeForce RTX 4050 Laptop GPU`, 640×640, batch 1, 120 timed iterations after 25 warmup.

Measured on two real val frames — **typical** (20 instances), **dense** (272 instances) — because post-processing cost scales with how many objects are in view. A single frame cannot describe both steady state and the tail a frame deadline has to survive.

Each cell is the **median of 3 interleaved repeats**, with `spread` giving the gap between the fastest and slowest repeat. Interleaving matters on a thermally-constrained laptop GPU: running each backend to completion in turn would confound backend with time, measuring whichever ran last on the hottest GPU. The spread is published because it is frequently larger than the gaps between neighbouring rows — differences smaller than it should not be read as a ranking.

**typical** — 20 instances

| backend | precision | median ms | spread | p95 ms | FPS | vs PyTorch FP32 |
|---|---|---|---|---|---|---|
| tensorrt | fp16 | 15.15 | ±15.0% | 19.26 | 66 | 2.68× |
| tensorrt | int8 | 18.69 | ±17.5% | 22.80 | 54 | 2.17× |
| onnxruntime | fp32 | 26.56 | ±13.8% | 30.35 | 38 | 1.53× |
| pytorch | fp32 | 40.63 | ±14.7% | 50.97 | 25 | 1.00× |
| pytorch | fp16 | 43.71 | ±5.9% | 54.41 | 23 | 0.93× |

**dense** — 272 instances

| backend | precision | median ms | spread | p95 ms | FPS | vs PyTorch FP32 |
|---|---|---|---|---|---|---|
| tensorrt | int8 | 30.69 | ±2.7% | 35.86 | 33 | 1.90× |
| tensorrt | fp16 | 31.32 | ±5.5% | 39.52 | 32 | 1.86× |
| onnxruntime | fp32 | 42.76 | ±9.1% | 51.60 | 23 | 1.36× |
| pytorch | fp32 | 58.32 | ±6.2% | 70.95 | 17 | 1.00× |
| pytorch | fp16 | 62.31 | ±3.2% | 76.28 | 16 | 0.94× |

Accuracy after export and quantisation, re-measured on the held-out test split — a speedup that loses the pallets is not a speedup:

| backend | mask mAP@50 | box mAP@50 |
|---|---|---|
| pytorch-fp32 | 0.5850 | 0.6624 |
| onnxruntime-fp32 | 0.5850 (+0.0000) | 0.6624 |
| tensorrt-fp16 | 0.5864 (+0.0014) | 0.6623 |
| tensorrt-int8 | 0.5351 (-0.0499) | 0.6230 |

**INT8 is not worth it on this model.** It costs 0.0513 mask mAP@50 (8.7% relative) against FP16, while its latency advantage sits inside the measurement spread — the two swap places between the typical and dense scenes. FP16 is effectively lossless here and is the deployment choice.

The reason INT8 gains so little is worth stating: at these object counts the cost is dominated by NMS and mask decoding, not by convolution arithmetic. Quantising the backbone optimises something that is not the bottleneck. The next real latency win would come from post-processing or a `max_det` cap, not from lower precision.

_All backends validated with rect=False so every one sees the same square-letterbox preprocessing. Ultralytics defaults PyTorch validation to rect=True (per-batch aspect ratio) while exported engines are fixed-square; comparing across that difference made the exports appear ~1.4 mAP better than their own source model. With preprocessing matched, PyTorch and ONNX Runtime agree to four decimal places (0.5850 mask mAP50)._

_Each timing brackets the call with torch.cuda.synchronize() and discards warmup iterations. Latency is end-to-end predict() including pre/post-processing, not raw kernel time. Speedups are computed against PyTorch FP32 within the same scene._

<!-- /RESULTS:BENCHMARK -->

---

## Reproducing

Requires an NVIDIA GPU. Developed on an RTX 4050 Laptop (6 GB), CUDA 12.6.

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

python scripts/01_download_dataset.py        # ~733 MB images + annotations
python scripts/02_build_dataset.py           # SAM annotation pass
python scripts/03_train.py --epochs 80
python scripts/04_track.py --auto
python scripts/05_export_benchmark.py
python scripts/06_report_figures.py
```

`02` and `03` are the long stages. Both are checkpointed by their outputs —
re-running skips work that already exists.

### Layout

```
src/warehouse_perception/
  annotation.py   SAM prompting, QC gates, polygon conversion
  coco.py         LOCO parsing, integrity checks, deterministic splitting
  tracking.py     sequence reconstruction, track-stability metrics
  benchmark.py    synchronised GPU timing, percentile latency
scripts/          numbered pipeline stages, each writes a json report
reports/          measured results (committed — these are the real numbers)
docs/             generated figures
```

---

## Notes and limitations

- **Masks are SAM-generated, not human-verified.** They are quality-gated, and
  the acceptance rate and fill-ratio distribution are reported, but this is
  model-assisted labelling — the accepted standard for bootstrapping
  segmentation from detection data, not a substitute for a human pass.
- **Tracking has no ground truth.** LOCO carries no track IDs, so MOTA and IDF1
  cannot be computed. The reported figures are stability proxies computed from
  predicted tracks (fragmentation, lifetime, ID churn) and are labelled as
  such throughout — they are deliberately *not* presented as MOTA.
- **Benchmarks are single-GPU, single-batch.** Numbers are from one RTX 4050
  Laptop at batch 1 and will differ on other hardware. The methodology
  (synchronised timing, discarded warmup, percentiles over 200 iterations) is
  in `src/warehouse_perception/benchmark.py`.
- **Split is by frame, not by capture session.** Frames from one recording can
  land in both train and val, so val metrics are optimistic relative to a
  fully unseen-site evaluation. A site-level split is the honest harder
  benchmark and is the obvious next step.

## Licence and attribution

Code in this repository is MIT. The LOCO dataset is the work of TUM fml and is
subject to its own licence — see [tum-fml/loco](https://github.com/tum-fml/loco).
