# M3-Lite: vehicle detection and CPU timing

**30 December 2026 · YOLOv8n · UA-DETRAC test subset**

The detector scored **82.52% mAP50** and **56.81% mAP50:95** for car and bus.
The CPU loop processed **5.48 frames/s** over 600 measured calls. Accuracy
used floating-point boxes; timing used the application’s detector wrapper.

## Data and configuration

We selected eight sequences before inference, two per weather condition,
to cover camera stability and vehicle categories. The 10,790 JPEGs (960×540)
matched official test XML one-to-one: 139,869 target boxes and 32 ignored
regions. These are frame-level annotations, not unique vehicles.

| Weather | Sequence IDs | Frames |
|---|---|---:|
| Sunny | `MVI_39311`, `MVI_39371` | 2,895 |
| Cloudy | `MVI_40701`, `MVI_40711` | 2,160 |
| Night | `MVI_40761`, `MVI_40775` | 3,005 |
| Rainy | `MVI_40863`, `MVI_40903` | 2,730 |

Sources: [selection and official XML](M0_ANNOTATIONS_REPORT.md), [JPEG mirror](https://huggingface.co/datasets/abhineet123/ua_detrac),
[M1 manifest and validation](M1_DATA_VALIDATION_REPORT.md). The selection
was deliberate and adjacent frames are correlated. Results describe these
sequences only. The COCO-style metrics and project ignore rule have no
verified equivalence to the official UA-DETRAC benchmark.

**Dataset credit:** Longyin Wen, Dawei Du, Zhaowei Cai, Zhen Lei, Ming-Ching Chang,
Honggang Qi, Jongwoo Lim, Ming-Hsuan Yang and Siwei Lyu,
[UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking](https://arxiv.org/abs/1511.04136),
*Computer Vision and Image Understanding* 193 (2020), 102907.

We follow the [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)
terms documented in M0/M1: attribution, noncommercial use and share-alike
for distributed adaptations. The [authors’ project page](https://sites.google.com/view/daweidu/projects/ua-detrac)
provides downloads and a citation but does not restate the license. Confirm
rights with the authors before reuse; the mirror’s `cc-by-4.0` tag differs.
This evaluation includes no dataset files, weights or third-party software.
The repository's [MIT license](../LICENSE) covers original code. Check
[Ultralytics' AGPL-3.0 and Enterprise terms](https://www.ultralytics.com/license)
for the software, weights and any integrated distribution or service.
The dataset and dependency licenses are independent of the repository license.

- **Host:** Intel Core i5-8265U (4 cores, 8 logical processors), 8 GiB installed RAM, Windows 11 build 26300, Balanced plan. CPU only, 7 PyTorch intra-op and 4 inter-op threads.
- **Runtime:** CPython 3.13.2, Ultralytics 8.4.127, torch 2.12.0+cpu, torchvision 0.27.0+cpu, NumPy 2.3.5, active OpenCV 4.10.0, psutil 7.2.2.
- **Model:** [COCO-pretrained `yolov8n.pt`](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt), unchanged. Seed 0, FP32, batch 1, BGR, `imgsz=640`, rectangular input `[1,3,384,640]`, no augmentation. Classes 2/3/5/7 (car/motorcycle/bus/truck); class-aware torchvision NMS at IoU 0.70, `max_det=300`.

## S5 accuracy

One sealed collection used `YOLO.predict(conf=0.001)` in sequence/frame order.
Of 2,587,850 returns, 2,587,814 were valid. We excluded 36 degenerate car
boxes (all below 0.01 confidence) without backfilling. **4,165/10,790 frames
(38.60%) reached 300 returns**, counting both streams. The floor, NMS and
cap limit the observable ranking. The number of lost candidates and their
effect on AP and recall cannot be recovered.

The primary rule, `project_ignore_v1`, removes predictions and ground truth
when the union of ignored regions covers ≥50% of the box’s clipped area.
Continuous XYXY clipping affected 15,401 targets, 16 regions and zero saved
valid predictions. The rule removed 1,130,604 detections and 5,162 targets
across all labels before matching. The other rows are sensitivity checks.

| Ignore policy | mAP50 | mAP50:95 | Pooled precision | Pooled recall |
|---|---:|---:|---:|---:|
| **Primary: both ≥50%** | **82.52%** | **56.81%** | **87.84%** | **68.99%** |
| Strict: both >50% | 82.52% | 56.81% | 87.84% | 68.99% |
| Predictions only ≥50% | 79.15% | 54.31% | 88.16% | 66.73% |
| Off | 74.45% | 51.55% | 66.55% | 69.06% |

| Primary | Targets | TP | FP | FN | AP50 | AP50:95 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Car | 101,450 | 66,900 | 8,634 | 34,550 | 76.7711% | 50.2657% | 88.57% | 65.94% |
| Bus | 21,517 | 17,936 | 3,112 | 3,581 | 88.2711% | 63.3546% | 85.21% | 83.36% |

[M2 matching](M2_EVALUATION_TOOL_REPORT.md) ranks all retained detections by
confidence per class, preserving return order for ties. Each prediction can
claim one unmatched same-frame, same-class target at highest qualifying IoU.
AP averages 101 interpolated recall points; AP50:95 averages AP over ten
IoU thresholds (0.50 to 0.95 by 0.05), rematching at each threshold.
mAP weights car and bus equally.
Precision and recall pool counts at confidence ≥0.40 and IoU ≥0.50
(84,836 TP, 11,746 FP, 38,131 FN). The strict and primary results agree;
that alone cannot rule out boxes exactly on the boundary.

Only car and bus have matching labels. At the primary operating point,
car/bus/truck predictions covered 47.76% of retained vans and 84.98% of
`others` (diagnostic only; reuse allowed). Motorcycles were excluded.
The 5,840 unmatched car/bus predictions overlapping those groups remain
false positives. In a separate full-ranking replay, 355 ignored detections
would have matched retained targets. Neither diagnostic changed scoring.

## CPU timing

Three fresh processes each excluded 20 warmups and measured the same 200
frames in order. For each sequence of length `N`, select zero-based indices
`floor((j + 0.5) × N / 25)` for `j = 0…24`. Warm up on the first 20 unselected
frames in sorted order (`MVI_39311`, frames 1–20). Keep every observation.

`perf_counter_ns` brackets file read, BGR decode and [VehicleDetector.detect](src/detector.py)
return. Detector time includes integer conversion. JPEG-inclusive time starts
before the read. The wrapper uses confidence 0.40; Ultralytics applies a strict
`>` cutoff. S5 replays `≥0.40` on low-floor float boxes, so it cannot establish
the exact accuracy of the integer boxes passed to DeepSORT.

| Repeat | Detector mean / p50 / p95 (ms) | JPEG-inclusive mean / p50 / p95 (ms) | Median FPS: detector / JPEG | Loop (s) | Actual FPS |
|---|---:|---:|---:|---:|---:|
| 1 | 146.647 / 142.589 / 159.115 | 173.407 / 169.667 / 186.148 | 7.01 / 5.89 | 37.7216320 | 5.30 |
| 2 | 139.745 / 138.155 / 151.889 | 164.128 / 162.706 / 177.255 | 7.24 / 6.15 | 35.8560809 | 5.58 |
| 3 | 139.867 / 139.389 / 144.817 | 164.167 / 164.019 / 169.184 | 7.17 / 6.10 | 35.8861807 | 5.57 |

P50 averages sorted ranks 100 and 101; nearest-rank p95 uses rank 190.
Median FPS = `1000 / p50_ms`. Actual throughput = frames / elapsed loop
seconds, including path resolution and between-frame checks. The combined
rate uses 600 frames divided by the sum of loop times. Startup, warmup and
output writes are excluded. No video capture, tracking, counting, speed
accuracy, rendering or dashboard performance was evaluated.

| Stage (ms): mean / p50 / p95 | Repeat 1 | Repeat 2 | Repeat 3 |
|---|---:|---:|---:|
| Read + decode | 26.761 / 27.078 / 29.282 | 24.382 / 24.598 / 26.209 | 24.300 / 24.730 / 26.096 |
| Preprocess | 6.134 / 6.151 / 6.806 | 6.090 / 6.132 / 6.675 | 6.077 / 6.115 / 6.646 |
| Inference | 135.623 / 131.628 / 147.878 | 128.932 / 127.534 / 140.319 | 128.962 / 128.439 / 133.893 |
| Postprocess | 3.486 / 3.478 / 3.936 | 3.342 / 3.341 / 3.710 | 3.416 / 3.437 / 3.759 |

The last three rows come from `predictor.speed`. The detector median ranged
from 138.155 to 142.589 ms; JPEG-inclusive medians ranged from 162.706 to
169.667 ms. Each repeat used AC power. Load, caching and thermal conditions
can affect timing; the reported 1,400 MHz readings cannot rule out throttling.

## Resources and integrity

| Phase | Power | Elapsed (s) | Peak working set (MB) | Sampled system peak (GB) |
|---|---|---:|---:|---:|
| Full collection | AC | 3,268.33 | 417.30 | 6.589 |
| S5 scoring | Battery | 1,005.68 | 235.88 | 5.575 |
| Timing 1 | AC | 99.91 | 389.00 | 5.615 |
| Timing 2 | AC | 75.52 | 393.31 | 5.567 |
| Timing 3 | AC | 75.19 | 392.91 | 5.493 |

Collection time is supervisor elapsed time. Scoring and timing show child
process wall time, including setup. MB/GB are decimal. System use = total
minus available. Sampling (nominally 50 ms for scoring, 100 ms for timing
plus frame checks) can miss brief peaks.
The 8 GB ceiling held; S5 peaked at 551.28 MB private commit against a 750 MB
target. S5 and timing required ≥1.25 GB initial headroom. Each timing process
finished within 600 s. No retries or tuning in these runs.

Independent arithmetic checks reproduced all 80 AP values from recorded
true-positive ranks and verified timing summaries from 600 rows. Matching
and inference were not independently repeated. The timing supervisor’s
`before.json` and `after.json` inventories matched for all 59 files
(45 collection, 10 S5 score, 4 S5 report). Lite assumes trusted
local execution, unchanged images and no concurrent writers. Path hashes
alone cannot verify image bytes. Python guards do not establish OS isolation,
native-code restrictions or tamper resistance (`strict_protocol_compliance=false`).

## Reproduction

Start in `smart-traffic-analyzer/`. The examples use PowerShell.
[Replay](m3/replay.py) needs only the standard library. `plan` checks
the three frozen path lists without opening any images. The short calculation
checks the headline arithmetic from the published values.

```powershell
python -B -S -m m3.replay plan
@'
from statistics import mean
tp, fp, fn = 66900+17936, 8634+3112, 34550+3581
print("mAP50, mAP50:95 (%)", round(mean([76.7711,88.2711]),2), round(mean([50.2657,63.3546]),2))
print("Precision, recall", f"{tp/(tp+fp):.2%}", f"{tp/(tp+fn):.2%}")
print("Actual FPS", round(600 / sum([37.721632,35.8560809,35.8861807]), 2))
'@ | python -I -S -B -
```

**Synthetic tests:** use a clean Python 3.11 environment. No model, dataset or
saved results are needed. The tests exercise [selection](m3/paths.py),
[storage](m3/storage.py), [reference scoring](m3/scoring.py),
[timing](m3/timing.py), replay and the portable tools below. The existing
CI workflow runs the application's [geometry tests](README.md#offline-geometry-demo).
Use the commands below for the additional evaluation suites.

```powershell
python -m pip install numpy==2.3.5 psutil==7.2.2 pytest==9.0.3
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -B -m pytest -q -p no:cacheprovider evaluation/tests m3/tests
python -B -m m3_lite_scoring --help
python -B -m m3_lite_timing --help
```

**Local inputs only:** substitute the actual paths below. The structure check
uses the [M1 manifest and XML layout](M1_DATA_VALIDATION_REPORT.md). It is
independent of both replay commands. `scores` expects the S5 directory with
`seal.json` and `scores/{results.json,rank_index.json,tp_positions.u32}`.
`timing` expects the verified record and the three `timing/<i>/milliseconds.jsonl`
and `runtime-<i>/receipt.json` files under `series/`.

```powershell
python -B -S -m evaluation.check_structure "$env:DETRAC_ROOT"
python -B -S -m m3.replay scores "$env:S5_ROOT"
python -B -S -m m3.replay timing "$env:TIMING_RECORD" "$env:TIMING_SERIES"
```

Replay checks the published digests, recomputes 80 AP values from recorded
ranks, checks the operating counts and recomputes latency and throughput.
Accuracy outputs are fractions. RAM peaks come from the verified record.
Use `summary.*.fps` for median FPS; the original record’s `timed_fps` uses
the mean. Replay does not repeat inference, matching or full collection
validation. Set `DETRAC_ROOT` to the dataset root containing `m1/` and
`annotations/`, `S5_ROOT` to the score directory, `TIMING_RECORD` to the
verified JSON file and `TIMING_SERIES` to the series directory as needed.
These private artifacts are absent from a public checkout.

## Portable tools

The two commands below perform **new work**. Use them only with separate
authorization, trusted local inputs outside the checkout and no concurrent
writers. Both print JSON. Neither is part of the synthetic test commands.

**Score saved detections.** The [compact scorer](m3_lite_scoring.py) uses
the M2 matcher and stable global confidence ranks for all four policies.
It requires NumPy and psutil as above, the exact M1 CSV, matching official
XML and an existing complete collection from [the worker](m3/workers.py).
Set `M3_COLLECTION` to the directory containing `inputs/full.txt` and
`full/` (seal, metadata and eight sequence directories). Preserve its
original directory name, which is bound into the seal. Set `M3_METADATA_SHA256`
to the independently trusted digest of `full/metadata.json`. The historical
value appears below. The scorer verifies the worker seal, markers, frame
ledgers and prediction files before and after matching. It reads no JPEGs
and reports fractions, including pooled precision and recall.

```powershell
python -B -m m3_lite_scoring --collection "$env:M3_COLLECTION" --metadata-sha256 "$env:M3_METADATA_SHA256" --manifest "$env:DETRAC_ROOT\m1\artifacts\m1_manifest.csv" --xml-dir "$env:DETRAC_ROOT\annotations\test-xml\DETRAC-Test-Annotations-XML"
```

This adapter does not recreate the original Windows authorization checks,
verify the pilot and supervisor receipts or emit S5 rank files. The private
collection, manifest creation scripts and original launch environment are
needed to reproduce the full historical workflow. Synthetic equivalence
tests compare the compact scorer against M2 on generated examples.

**Measure CPU latency.** The [timing runner](m3_lite_timing.py) needs the M1
image layout, a trusted local `yolov8n.pt` matching the hash below and a
separate CPU environment with the runtime packages listed above. Set
`YOLO_WEIGHTS` to that file. Use compatible CPU builds of torch and
torchvision and one OpenCV installation. `requirements.txt` alone does
not pin the measured versions. `--measure` launches three sequential fresh
processes, each with a 600-second timeout and no retry. It excludes warmups,
records the observed thread profile and reports per-repeat statistics
and combined loop throughput. It retains no images, detections or raw logs.

```powershell
python -B -m m3_lite_timing --measure --m1 "$env:DETRAC_ROOT\m1" --weights "$env:YOLO_WEIGHTS"
```

The historical [detector source](https://github.com/abdallah-mo/Ai-projects/blob/c2fb096477de7b24b1a5dbd6178a4a10f5f668fc/smart-traffic-analyzer/src/detector.py)
loaded YOLO at module import. The current wrapper defers that import until
construction. `detect()` is unchanged. The portable runner uses this current
wrapper and the same sampling and clock boundaries. It requests offline
operation and checks effective settings, but cannot enforce network isolation,
image provenance, AC power, the original process monitor or identical system
load. Its between-frame checks differ, which can affect throughput.
Both portable adapters were tested with synthetic inputs only. All benchmark
numbers above come from the original recorded runs.

## Integrity references

SHA-256 references for byte-level comparison:

| Artifact | SHA-256 |
|---|---|
| M1 manifest | `e410e60b238d2a0fbe6f7eaed2e2ead4ec85eec55a6ec61093d1799d2b67d7ec` |
| Weights | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |
| Original detector file (Windows CRLF) | `d934688dbb29ad089c383c1c4f3b867d78836c103375a2c4f7b7b7742f08189c` |
| Full collection metadata | `b0c1eb17c6a39e209dda0ea82836471802b262414b3573046a051177edfaf50b` |
| S5 results | `698f9bcf5f8df295d5d23c22504f7765c17d177331b5819a0a78729a819d56c3` |
| S5 seal | `0b0222b0efc00eed1cf243b10baf149611cbb7836efff57ba8fa68fba85936ae` |
| Timing record | `96c59e6c7fd420d37a68beab3844a7c03b421964d323977ea1c957b5e67bb372` |
| Timing sample list | `7419c3c53676390dc69238de9e9fb363dc6bd9a1b609ce8b6be961b7be940b9f` |
| Warmup list | `9d81294f15c0ded4963d1604df91f81ac941065a26429037a19bdc77e327204d` |
