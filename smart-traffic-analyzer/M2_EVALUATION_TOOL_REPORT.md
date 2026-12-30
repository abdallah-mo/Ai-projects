# M2 — Detection evaluation tool and synthetic verification

> Historical milestone. See [M3-Lite](M3_LITE_EVALUATION.md) for subsequent results, current reproduction limits and dataset terms. `$HOME` denotes the local user directory.

**20 December 2026 · M2 follow-up complete, awaiting owner review · M3 not authorized**

The owner approved EGM round 1, the M1 report and M2 only. The isolated evaluator passed all **93 synthetic tests**, including the 76 original cases. A separate read-only check during the initial M2 implementation matched the approved manifest and eight XML files to the M0/M1 references. **Synthetic results are not model performance.** No model ran, no weights were loaded, and no real detections were produced or used. There are no measured accuracy, tracking, inference-time or FPS results from M2.

**`project_ignore_v1`: a project policy, NOT the verified official UA-DETRAC rule.** Every selected sequence has ignored regions. Without explicit policy selection, `evaluate()` continues to raise `UnresolvedIgnorePolicyError` for any selection containing regions, even with no predictions. The follow-up used synthetic inputs only.

## 1. Scope and implementation

All new Python files live in [evaluation/](evaluation/). The runtime uses Python's standard library. Tests use the existing pytest installation. Nothing was installed, upgraded or downloaded.

| File | Responsibility |
|---|---|
| [models.py](evaluation/models.py) | Immutable frame-associated records, original and clipped boxes, image paths, per-sequence regions and subset selection. |
| [loader.py](evaluation/loader.py) | Parse M1-format CSV and official XML; verify keys, metadata, counts and XML hashes. |
| [check_structure.py](evaluation/check_structure.py) | Separate, read-only comparison against fixed M0/M1 references. Stops on a mismatch. |
| [geometry.py](evaluation/geometry.py) | Continuous XYXY geometry, clipping, intersection, IoU and exact rectangle-union coverage. |
| [matching.py](evaluation/matching.py) | Policy selection and settings, unresolved-policy guard, stable confidence ranking and one-to-one assignment. |
| [metrics.py](evaluation/metrics.py) | Operating-point counts, precision and recall, 101-point interpolated AP and means. |
| [coverage.py](evaluation/coverage.py) | Independent `van` and `others` coverage and a separate unmatched-detection counter. |
| [evaluator.py](evaluation/evaluator.py) | Public `evaluate()` entry point, pre-match filtering, independent diagnostic replay and structured results. |
| [tests/](evaluation/tests/) | Synthetic CSV/XML fixtures, hand-calculated examples and assertions. |

### Input and scoring contract

- `load_dataset(manifest, xml_dir, manifest_sha256=...)` joins by `(sequence, frame_num)`, independently of row order. Duplicate keys, missing counterparts, inconsistent folder or filename, invalid dimensions, duplicate within-frame target IDs and XML/manifest count differences stop loading. `relative_path` must match `images/<hf_dir>/imgNNNNN.jpg`. Paths are strings; the loader never opens JPEGs.
- The CSV header follows [M1 §8.2](M1_DATA_VALIDATION_REPORT.md). Each selected XML file is hashed and parsed separately. The source of class labels is the XML `vehicle_type`. Sequence-level `ignored_region/box` records are stored once per sequence. No frames or labels are synthesized from real data.
- `GroundTruth(frame, target_id, label, original)` and `Detection(frame, label, confidence, original)` retain their input `Box` and expose a clipped evaluation `box`. XML `(left, top, width, height)` becomes `(left, top, left + width, top + height)`. Clip to `[0, 960] × [0, 540]`, including ignore boxes. Use continuous area without a `+1` adjustment. Reject non-finite coordinates, non-positive area before or after clipping, and confidence outside `[0, 1]`.
- `evaluate(data, detections, frame_keys=..., ignore_policy=...)` takes supplied records only. Omitting `frame_keys` selects all frames. Selection filters targets, detections, paths and applicable sequences before scoring. Unknown keys fail. The original input order breaks equal-confidence ties, so no separate caller-supplied index is needed.
- After ignored-region filtering, rank retained `car` and `bus` predictions globally by descending confidence within each class. Match only within a frame and class. Take the highest IoU among unmatched targets at or above the threshold; equal IoU favors the smaller target ID. Assign each target once. Unmatched retained compatible predictions remain false positives (FPs), including predictions overlapping `van` or `others`. Each unmatched retained compatible target is a false negative (FN).
- **AP:** Start fresh assignments at IoUs `0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95`. Keep the full confidence ranking. At each of 101 recall points `0, 0.01, …, 1`, take the highest precision at or above that recall, using zero for unreached points. Average those samples. AP@50 uses the first threshold; AP@50:95 averages all ten. Each mAP gives car and bus equal weight. This is the approved COCO-style calculation. [M0 §8.1](M0_ANNOTATIONS_REPORT.md) describes official UA-DETRAC evaluation at IoU 0.7 with 11-point AP. No full benchmark equivalence, detection cap, area split or crowd rule is assumed.
- **Operating point:** Separately match predictions with confidence ≥ 0.4 at IoU ≥ 0.5. Precision = TP / (TP + FP); recall = TP / (TP + FN). Zero denominators yield `None`. A supported class with no predictions has AP zero. An absent class has undefined AP, so both two-class means are undefined. The result includes warnings.
- **Coverage:** For each `van` and `others` target, choose among `car`, `bus` and `truck` predictions in its frame at confidence ≥ 0.4 and IoU ≥ 0.5. Prefer greater IoU, then greater confidence, then earlier input. Reuse is allowed across diagnostic targets. Report the four counts `(car, bus, truck, not detected)` and fraction covered; an empty group has undefined coverage. No AP, precision or recall for these groups. `truck` is eligible only as a diagnostic prediction. `motorcycle` is excluded from scoring and coverage.
- **Additional diagnostic:** `unmatched_overlapping_van_or_others` counts each unmatched operating-point car/bus detection once if it overlaps any `van` or `others` target in the same frame at IoU ≥ 0.5. It never changes matches or metrics. See T73.

### Ignored-region policy and sensitivity settings

The owner specified `project_ignore_v1` based on a convention seen in third-party work. The literature differences identified in the owner's instructions are the treatment of equality (`>=` versus `>`) and whether to filter ground truth alongside detections or keep all ground truth. The repository provides no primary reference resolving those differences. The convention has not been verified against the official toolkit. No equivalence with the official protocol is claimed.

```python
result = evaluate(data, detections, ignore_policy="project_ignore_v1",
                  threshold=0.5, inclusive=True, apply_to_gt=True)
```

1. Select frame keys and use the clipped evaluation copies. For each box `B`, use only the clipped ignored regions of its sequence. A sequence without regions keeps all its boxes. Otherwise compute `area(B ∩ union(regions)) / area(B)`. For ground truth, the denominator is that ground-truth box's own clipped area.
2. Intersect each region with `B`, split at the distinct x edges, merge overlapping y intervals within each strip, and sum strip width times covered height. This counts overlapping areas once. Rational arithmetic preserves the supplied coordinates through the area calculation. Thresholds use their decimal representation, so `0.4` compares equal to `2/5`.
3. By default, remove boxes with fraction **≥ 0.5** before any scoring match, confidence cut or AP ranking. This applies to detections of all classes and to all four ground-truth classes. Removed predictions contribute neither TP nor FP. Removed targets contribute neither FN nor `N_GT`. Both are absent from coverage and the unmatched-detection diagnostic. Clipping counts still describe the full selected input before removal.
4. `result.ignore_settings` records the choice. `ignored_detections` counts removed records, including duplicates. `ignored_ground_truth` gives separate `car`, `bus`, `van` and `others` counts, including zeros.
5. `ignored_detections_would_match` answers a separate question: how many removed predictions would have won a match if all selected predictions had been available against the **retained** targets? Replay the full confidence ranking at IoU ≥ 0.5 using the same frame, class, one-to-one and tie rules for `car` and `bus`. There is no confidence floor in this replay. Count only matches assigned to removed predictions. Retained predictions compete at their original rank. The replay cannot change scoring assignments or metrics.

| Selection or parameter | Behavior |
|---|---|
| Omitted, `None` or `IgnorePolicy.UNRESOLVED` | Raise `UnresolvedIgnorePolicyError` if the selected sequences contain any ignored regions. |
| `"project_ignore_v1"` or `IgnorePolicy.PROJECT_IGNORE_V1` | Enable the project rule with the defaults above. |
| `threshold` | Finite number from 0 through 1; changes only the ignored-area cutoff. |
| `inclusive=False` | Require a strictly greater fraction (`>`); equality survives. |
| `apply_to_gt=False` | Filter detections and retain all ground truth. |
| `"off"` or `IgnorePolicy.OFF` | Explicitly disable filtering for both sides, even when regions are present. |

No sensitivity variant or project policy was run on real data.

### Sources for project_ignore_v1

The UA-DETRAC paper provides benchmark context. The third-party sources below describe a common convention and its variants. **These sources have not been verified against the official UA-DETRAC evaluation toolkit.** The repository contains no copies of the sources.

On 2026-12-20, the coding agent retrieved the UA-DETRAC paper, ACRTrack, VehicleDetection, the PMC article and py-motmetrics PR 135. The chat assistant had found these five sources earlier through web search.

| Source | What it describes |
|---|---|
| [UA-DETRAC paper](https://arxiv.org/pdf/1511.04136) | The benchmark excludes background areas marked in opaque black. The passages checked specify neither an overlap calculation nor a cutoff. |
| [ACRTrack](https://github.com/bugmaker10086/ACRTrack) | A detection is removed when the union of ignored regions covers at least 50% of its area. Overlapping regions count only once. |
| [VehicleDetection](https://github.com/vietanhnguyen2/VehicleDetection) | The 50% overlap cutoff includes equality and applies to both predictions and ground-truth boxes. |
| [Vehicle following distance study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13765599) | The authors discard detections with more than half their area inside an ignored region. This wording uses a strict boundary. |
| [IET Computer Vision study](https://doi.org/10.1049/cvi2.70052) | A search-result excerpt indicated that lowering the exclusion threshold removes more ground-truth boxes and can change the reported metrics. Wiley returned HTTP 403 for the full article. **Threshold finding: not verified from full text.** |
| [py-motmetrics pull request 135](https://github.com/cheind/py-motmetrics/pull/135) | The proposed filter checks whether a box's center lies inside an ignored region. It does not calculate the fraction of the box covered. |

## 2. Read-only structural verification (initial M2 run)

From `smart-traffic-analyzer/`, outside pytest:

```powershell
python -B -m evaluation.check_structure "$HOME\datasets\ua-detrac"
```

The script checks `m1\artifacts\m1_manifest.csv` and the selected files in `annotations\test-xml\DETRAC-Test-Annotations-XML\`. It verifies the manifest hash before parsing and compares XML bytes with the hashes in that manifest. It checks each sequence's frame range against the approved selection. No JPEG was opened or decoded, no data was written under the dataset root, and no score was calculated on these annotations. Dimensions and image paths were checked as manifest metadata. Physical JPEG validation remains the evidence from M1.

### Actual output

```text
PASS manifest SHA-256: e410e60b238d2a0fbe6f7eaed2e2ead4ec85eec55a6ec61093d1799d2b67d7ec
PASS sequences: 8
PASS all selected XML SHA-256 values match the manifest
PASS MVI_39311 (frames, targets, ignores): (1505, 22457, 7)
PASS MVI_39371 (frames, targets, ignores): (1390, 6491, 2)
PASS MVI_40701 (frames, targets, ignores): (1130, 15879, 2)
PASS MVI_40711 (frames, targets, ignores): (1030, 7829, 3)
PASS MVI_40761 (frames, targets, ignores): (2030, 20981, 2)
PASS MVI_40775 (frames, targets, ignores): (975, 11165, 6)
PASS MVI_40863 (frames, targets, ignores): (1670, 32703, 5)
PASS MVI_40903 (frames, targets, ignores): (1060, 22364, 5)
PASS manifest rows / XML frames joined 1:1 (960x540 metadata): 10790
PASS target boxes: 139869
PASS car: 104552
PASS bus: 23050
PASS van: 7740
PASS others: 4527
PASS ignored boxes: 32
PASS out-of-bounds targets: 15401
PASS out-of-bounds ignored boxes: 16
```

References: [M0 §§7.2–7.3](M0_ANNOTATIONS_REPORT.md) and [M1 §§5.3, 6, 6.1 and 8.2](M1_DATA_VALIDATION_REPORT.md).

| Quantity | Reference | Observed | Difference |
|---|---:|---:|---:|
| Sequences | 8 | 8 | 0 |
| Joined frames | 10,790 | 10,790 | 0 |
| Targets | 139,869 | 139,869 | 0 |
| Car | 104,552 | 104,552 | 0 |
| Bus | 23,050 | 23,050 | 0 |
| Van | 7,740 | 7,740 | 0 |
| Others | 4,527 | 4,527 | 0 |
| Ignored boxes | 32 | 32 | 0 |
| Out-of-bounds targets | 15,401 | 15,401 | 0 |
| Out-of-bounds ignored boxes | 16 | 16 | 0 |

## 3. Synthetic test execution

Windows, Python 3.13.2, pytest 9.0.3, pluggy 1.6.0. From `smart-traffic-analyzer/`:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -B -m pytest evaluation/tests/ -v -p no:cacheprovider
python -B -m pytest evaluation/tests/ -q -p no:cacheprovider
```

The original M2 suite had 76 tests. With the follow-up cases, the full quiet run produced:

```text
........................................................................ [ 77%]
.....................                                                    [100%]
93 passed in 1.06s
```

The time describes pytest execution only. Tests use hand-constructed records or synthetic CSV/XML in pytest temporary directories. The follow-up did not access the real dataset. A focused rerun of T29, T72, T86 and T93 also passed (`4 passed, 89 deselected in 0.43s`).

### Test register

**All cases below passed.** Boxes use XYXY unless specified. The shared [examples](evaluation/tests/examples.py) use A = `(0,0,10,10)`, B = `(20,0,30,10)`, C = `(5,0,15,10)`, D = `(0,0,5,10)`, E = `(0,0,7.5,10)`, F = `(0,0,4.9,10)` and region I = `(0,0,20,20)`. Counts in triples are `(TP, FP, FN)`.

#### [Matching](evaluation/tests/test_matching.py)

| Test | Input and verified outcome |
|---|---|
| T01 | A against A: IoU 100/100 = 1; `(1,0,0)`, precision and recall 1. |
| T02 | Two detections of A, one target: `(1,1,0)`, precision 1/2, recall 1, AP@50 1 because the TP ranked first. |
| T03 | Bus prediction on car A: one car FN, one bus FP, car AP zero. |
| T04 | Only A detected among A and B: `(1,0,1)`, precision 1, recall 1/2. |
| T05 | Prediction on an empty frame: `(0,1,0)`, precision 0, recall undefined. |
| T06 | A versus D: IoU 50/100 = 0.5 passes. |
| T07 | A versus F: IoU 49/100 = 0.49 fails; `(0,1,1)`. |
| T08 | A versus C: IoU 50/150 = 1/3 fails; `(0,1,1)`. |
| T09 | A versus B: zero overlap; `(0,1,1)`. |
| T10 | Same box in a different frame: one FP and one FN. |
| T11 | Same box and number in different sequences: one FP and one FN. |
| T12 | Equal scores preserve order: FP then TP gives AP 1/2; reversing them gives 1. |
| T13 | Two equally overlapping targets in reverse ID order: ID 1 wins. |
| T14 | Two A detections against A and D: the second takes D at 0.5 after A is claimed; two TPs. |

#### [Geometry and ignored regions](evaluation/tests/test_geometry.py)

| Test | Input and verified outcome |
|---|---|
| T15 | XML XYWH `(100,50,80,40)` becomes `(100,50,180,90)`. |
| T16 | `(950,530,961,540.5)` clips to `(950,530,960,540)`; area 115.5 becomes 100. |
| T17 | `(-2,-1,10,10)` clips to A. |
| T18 | In-bounds A stays unchanged; zero clipped targets. |
| T19 | Original width zero raises a validation error. |
| T20 | A box entirely beyond the right edge has zero clipped area and raises an error. |
| T21 | The clipped target retains its original `(950,530,961,541)` separately. |
| T22 | Boxes sharing only an edge have IoU zero. |
| T23 | NaN and both signs of infinity are rejected. |
| T24 | A inside I: intersection 100; IoU 100/400 = 0.25; detection fraction 100/100 = 1. |
| T25 | `(15,0,25,10)` partly inside I: intersection 50; IoU 50/450 = 1/9; detection fraction 50/100 = 0.5. |
| T26 | Disjoint detection and region: both overlap measures zero. |
| T27 | Without policy selection, a perfect match inside I still raises the policy error. |
| T28 | Selecting only a different sequence without regions leaves its FP unaffected. |
| T29 | Nonempty regions block evaluation with implicit or explicit `UNRESOLVED`, including empty predictions. |

#### [Metrics](evaluation/tests/test_metrics.py)

| Test | Input and verified outcome |
|---|---|
| T30 | Swapping confidence order from TP first to FP first changes AP from 1 to 1/2. |
| T31 | Perfect car and bus predictions give AP 1 at every threshold and both mAP values 1. |
| T32 | Both classes present, no predictions: per-class recall and AP zero, precision undefined, both means zero. |
| T33 | One perfect detection for two targets reaches recall 0.5; 51 of 101 recall points contribute 1, AP = 51/101. |
| T34 | A versus E at IoU 0.75: six thresholds pass, four fail. AP@50 = 1; AP@50:95 = 6/10. |
| T35 | Two car targets detected, one bus missed: equal class mean `(1 + 0)/2 = 0.5`. |
| T36 | Scores 0.90 TP, 0.60 FP, 0.30 TP: operating precision and recall 1/2; AP = `(51 + 50 × 2/3)/101 = 253/303`. |
| T37 | Confidence exactly 0.4 is included; precision and recall 1. |
| T38 | Correct detection at 0.39: operating recall 0 and precision undefined; AP 1. |
| T39 | Higher-scored FP in a second frame precedes the TP globally; AP 1/2. |
| T40 | No bus ground truth: bus AP and both two-class means undefined, with warning. |

#### [Coverage](evaluation/tests/test_coverage.py)

| Test | Input and verified outcome |
|---|---|
| T41 | Four vans yield `(2,1,0,1)` and coverage 3/4. |
| T42 | Two `others` targets yield `(0,0,1,1)` and coverage 1/2; no truck AP. |
| T43 | A motorcycle prediction alone leaves a van uncovered. |
| T44 | IoU 0.5 and confidence 0.4 both qualify for coverage. |
| T45 | Competing predictions resolve by IoU, then confidence, then earlier input. |
| T46 | A car prediction on a van remains an FP; van coverage 1, car support 0. |
| T47 | One prediction covering two vans at IoUs 1 and 0.5 gives coverage 2/2. |
| T48 | A prediction at 0.39 cannot cover a van at the operating point. |
| T73 | Two of three operating-point FPs overlap diagnostic targets; each counts once. Per-class counts, all AP values and mAP remain unchanged. See arithmetic below. |

**T73 arithmetic:** Car A and bus B are correctly matched. A duplicate car A overlaps both van A and `others` D, contributing **1**. An unmatched bus D at 0.4 overlaps those targets, contributing **1**. A car FP at B contributes **0**. The matched A, a 0.39 prediction, truck and motorcycle contribute **0**. The counter is `1 + 1 + 0 = 2`, while car FP = 2 and bus FP = 1. Removing the diagnostic targets gives counter 0 with identical class results. A separate boundary assertion checks one unmatched D against van A at IoU exactly 0.5.

#### [Loader](evaluation/tests/test_loader.py)

| Test | Input and verified outcome |
|---|---|
| T49 | Two manifest rows in reverse order join correctly to two XML frames and their paths. |
| T50 | Repeated manifest key is rejected. |
| T51 | Repeated XML frame number in one sequence is rejected. |
| T52 | XML frames 1 and 2, manifest only 1: identifies missing manifest frame 2. |
| T53 | Manifest frames 1 and 2, XML only 1: identifies missing XML frame 2. |
| T54 | Frame 1 in two sequences yields two distinct keys. |
| T55 | Width 959 or height 539 fails the 960×540 metadata requirement. |
| T56 | `img00001.jpg` for frame 2 is rejected. |
| T57 | Reported total 3 for two class entries is rejected. |
| T58 | Two reported cars versus one car and one bus fails despite equal totals. |
| T59 | Duplicate ID 1 within a frame is rejected. |
| T60 | Missing sequence XML raises a file error. |
| T61 | Three frames share two sequence-level regions, stored once. |
| T62 | One of two targets and one ignore box exceed bounds; clipping counts are 1 and 1. |
| T63 | XML `truck` is rejected as an unsupported ground-truth class. |
| T64 | Zero density and an empty target list load as a known empty frame. |
| T65 | Density 2 with one target is rejected. |
| T74 | Incorrect manifest or XML SHA-256 raises an error. |
| T75 | Missing column, empty sequence, frame 0, negative count, escaping path and duplicate image path are rejected. |

#### [Integration and isolation](evaluation/tests/test_evaluator.py)

| Test | Input and verified outcome |
|---|---|
| T66 | A prediction for an unknown frame fails validation. |
| T67 | Synthetic CSV/XML to results: both mAP values 1, van coverage 0, `others` coverage 1. |
| T68 | Two evaluations of identical inputs yield equal results. |
| T69 | Evaluation preserves synthetic fixture hashes and record values; one detection clips. |
| T70 | Static import check enforces standard-library and package-local imports in the tool modules. |
| T71 | A versus E at thresholds 0.5, 0.8 and 0.5 yields TP, FP, TP; assignments reset. |
| T72 | Keeping frame 1 in each of two sequences produces the same entire result as supplying only those frames. The excluded frame affects the full result but contributes no subset clipping, matching or diagnostic counts. |
| T76 | Out-of-range or non-finite confidence, invalid prediction labels and unknown subset keys are rejected. |

#### [Project policy: hand-calculated expectations](evaluation/tests/test_ignore.py)

These cases use the same A–F and I as above. Let S = `(0,0,4,10)`, H = `(15,0,25,10)`. Unless stated otherwise the project defaults apply.

| Test | Synthetic input, calculation and verified outcome |
|---|---|
| T77 | A inside I: `100/100 = 1`. Remove the higher-scored FP before ranking. B touches I at an edge, so its correct prediction remains: `(1,0,0)`, AP@50:95 = 1. |
| T78 | H against I: `5 × 10 / 100 = 0.5`. Inclusive removal gives one removed detection and zero FP. |
| T79 | Shift H right by `1/64`: `(5 − 1/64) × 10 / 100 = 319/640 = 0.4984375`. Keep it; one FP on an empty frame. |
| T80 | R1 = A `(0,0,10,10)` and R2 = C `(5,0,15,10)` cover `100 + 100 − 50 = 150`. For `(0,0,w,10)` with `w = 15, 30, 31`, the fractions are `150/150 = 1`, `150/300 = 0.5`, `150/310 = 15/31 < 0.5`. Remove, remove, keep. Summing without subtracting overlap would incorrectly remove the last box. |
| T81 | Three rectangles inside A cover `24 + 24 − 8 + 12 = 52` square units including a separated y interval. Repeating the rectangles leaves `52/100 = 0.52`; remove. |
| T82 | Identical A records in S1 and S2, I only in S1: remove 1 prediction and 1 car target in S1. S2 retains 1 TP. Zero removed predictions can match across sequences. |
| T83 | Four targets at A, one per class, plus a detected car B. Remove `(1,1,1,1)` by class. Car support `2 − 1 = 1`, bus support `1 − 1 = 0`, zero FN for both. Car AP = 1; bus AP and both coverage fractions undefined. |
| T84 | H at exactly 1/2 on both sides: strict `>` retains both, giving 1 TP. With inclusive filtering and `apply_to_gt=False`, remove only the prediction: support 1, FN 1, AP 0, replay counter 1. |
| T85 | Explicit `off` retains A inside I for 1 TP. With S covering `40/100 = 0.4` of A, threshold 0.25 removes both sides; 0.75 retains both. |
| T86 | S covers `40/100 = 0.4` of A and `40/50 = 0.8` of D. Keep car GT A; remove two duplicate car D predictions at 0.3 and one bus D. `IoU(A,D) = 50/100 = 0.5`. One car wins; the duplicate and wrong class contribute zero. Counter = 1, scored FN = 1, AP = 0. Adding retained car A at 0.2 or 0.9 makes the replay counter 1 or 0, respectively; scored AP stays 1 in both cases. |
| T87 | Four D predictions (car, bus, truck, motorcycle) each have `40/50 = 0.8` inside S. Remove all 4. Van and `others` at A remain; each has coverage `0/1`. Both diagnostic counters and both FP counts are zero. |
| T88 | `(950,530,970,550)` clips to area `10 × 10 = 100`. Region `(945,525,955,550)` clips at y = 540. Overlap is `5 × 10 = 50`; `50/100 = 0.5` removes both prediction and GT. One clip each for GT, detection and region. |
| T89 | Select frame 1 in S1 and S2, dropping S1 frame 2. I removes A on both sides in S1. S removes D and keeps A in S2. Totals: `1 + 1 = 2` predictions removed, 1 GT removed, 1 replay match. Entire result equals evaluation of only those frames. |
| T90 | With I present, `None` raises the unresolved-policy error. An unknown name, cutoff outside `[0,1]`, non-finite cutoff, boolean cutoff and non-boolean switches are rejected. |
| T91 | Five integer rectangles give `2^5 = 32` subsets. For each, compare the strip calculation to the number of distinct covered unit cells divided by `20 × 20 = 400`. All 32 agree. |
| T92 | S removes GT D (`40/50`) and keeps prediction A (`40/100`). Even at IoU 0.5 the removed GT cannot match. Result `(0,1,0)`. |
| T93 | At decimal threshold 0.4, `40/100 = 2/5` exactly. Inclusive mode removes both records; strict mode removes neither. This case initially exposed a binary floating-point cutoff error; using the configured decimal cutoff fixed it. |

## 4. Preservation and open items

Before implementation, the file list and individual SHA-256 values covered all 22 existing files in `smart-traffic-analyzer/` plus `.github/workflows/ci-traffic.yml`. The pre-existing file set and contents were unchanged after implementation. The aggregate SHA-256 over the sorted Windows paths and binary file digests was `cfd20ee6b9c3eb7c5a580420ae973265bce83deab6712b6f9bdab4578e8a43e4`. The new deliverables are `evaluation/` and this report. No staging or commit was performed.

The follow-up baseline covered 41 project files and the CI workflow. The aggregate SHA-256 for all 42 paths and file digests was `e2904f12bc19bca2f52859a7c33c767f723b66b6a615b9796808b6b3a02ddc67`. Only this report and `evaluation/evaluator.py`, `evaluation/geometry.py` and `evaluation/matching.py` changed. The sole addition was `evaluation/tests/test_ignore.py`. The remaining 38 files had the same aggregate before and after: `5fc5e25a00718e5b1eaa42df816139b4126e2313e1c9337f693e839593b44b4e`.

**Open item — official exclusion rule: not verified.** The historical handoff, [M0](M0_ANNOTATIONS_REPORT.md) and [M1](M1_DATA_VALIDATION_REPORT.md) do not establish the official algorithm. The project convention cannot establish official benchmark comparability. M3 requires separate owner authorization and has not started.
