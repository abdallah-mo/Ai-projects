# Smart Traffic Analyzer

[![Traffic geometry](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-traffic.yml/badge.svg)](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-traffic.yml)

Study vehicle crossings in fixed-camera video using a CLI (`main.py`) or Streamlit dashboard (`app.py`).

```mermaid
flowchart LR
  V[OpenCV frames] --> Y[YOLO vehicle boxes]
  Y --> T[DeepSORT track IDs]
  T --> B[Bottom center crosses horizontal line]
  B --> C[Count once per ID]
  T --> S[Center displacement and rolling speed]
  S --> A[Annotated frames]
  C --> A
```

Detect cars, motorcycles, buses and trucks in video with YOLO. DeepSORT links
detections across frames. The Streamlit dashboard exports crossing events as
CSV; the command-line pipeline writes an annotated video and prints a summary.

## M3-Lite results

On **10,790 frames from eight selected UA-DETRAC test sequences**, COCO-pretrained
YOLOv8n achieved **82.52% mAP50** and **56.81% mAP50:95** for **car and bus**.
Pooled precision was **87.84%** and recall **68.99%** at confidence ≥0.40 and
IoU ≥0.50. The 300-detection cap was reached on **38.60% of frames**.

These COCO-style scores weight the two classes equally for mAP and use a
project-specific ignore rule. The deliberately selected sequences contain
correlated frames. The results have no official UA-DETRAC leaderboard standing.

On an Intel Core i5-8265U, median detector latency was **138.2–142.6 ms**
across three repeats (7.01–7.24 median-derived FPS). The measured loop processed
**5.48 frames/s** including JPEG reads, decoding and between-frame checks.
These measurements cover detection only. Full video throughput, tracking,
counting and speed accuracy remain unmeasured.

[Evaluation report, attribution and reproduction commands](M3_LITE_EVALUATION.md) ·
[Dataset validation](M1_DATA_VALIDATION_REPORT.md) · [Scoring rules](M2_EVALUATION_TOOL_REPORT.md)

## Offline geometry demo

From this directory in a fresh Python 3.11 environment:

```sh
python -m pip install numpy opencv-python pytest
python -m pytest tests -q
python -c "from src.utils import calculate_speed; print(calculate_speed((0,0),(3,4),20,10))"
```

Expected: `36.0` km/h. Five pixels per frame at 20 FPS and **10 pixels per metre** give 10 m/s. Calibrate using a known distance at road level. The CLI uses `--pixel-to-meter` for this scale and `--line-y` for relative line height. In image coordinates y increases downward. Downward crossings move from y ≤ line to y > line. A stationary point on the line adds nothing.

## Run the application

Use Python 3.11 and a video you have permission to process.
From an existing checkout, start in `smart-traffic-analyzer/`.
For a new checkout:

```bash
git clone https://github.com/abdallah-mo/Ai-projects.git
cd Ai-projects/smart-traffic-analyzer
```

The application dependencies are minimum versions. The evaluation report
lists the measured environment.

```bash
python -m venv .venv
# Activate with ONE of the following commands:
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Windows cmd: .venv\Scripts\activate.bat
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Dashboard:** `python -m streamlit run app.py`. Upload an MP4, AVI, MOV or
MKV video. Choose a model and confidence threshold in the sidebar, set the
line where vehicles fully pass and calibrate the scene scale. Watch the
annotated frames, counts and density, then download the crossing events as CSV.

**CLI:** replace `traffic.mp4` with your input file. Omit `--device cpu` for
automatic device selection. The default YOLO weights
may download on first use. Pass a trusted local weights path with `--model`
to select an existing file.

```bash
python main.py --video traffic.mp4 --output outputs/annotated.mp4 --device cpu
python main.py --help
```

| Option | Default | Meaning |
|---|---|---|
| `--video` | required | Input video |
| `--output` | `outputs/output.mp4` | Annotated video |
| `--model` | `yolov8n.pt` | YOLO weights |
| `--confidence` | `0.4` | Detection threshold |
| `--line-y` | `0.6` | Line position as a fraction of image height |
| `--pixel-to-meter` | `10.0` | Pixels per meter |
| `--device` | auto | For example, `cpu` or `cuda:0` |
| `--show` | off | OpenCV preview; requires a GUI-enabled build |

## Interpreting the output

Each track ID can count once, when its box’s bottom center crosses the line
downward. A lost or reassigned ID can change the count. Speed is estimated
from box-center displacement, frame rate and pixels per meter, then smoothed
over five frames. Calibrate against a known distance near the line; a single
scale cannot correct for perspective across the entire scene.

See [detection](src/detector.py), [tracking](src/tracker.py) and
[crossing and speed calculations](src/utils.py). The benchmark uses separate
accuracy and timing procedures. Running the application does not reproduce it.

## Further evaluation of the full pipeline

Freeze the code revision, model checksum, thresholds, line, camera scale, device and frame sampling. Hold out complete camera scenes and independently label boxes, persistent identities and crossing events. Compare against a fixed detector and tracker baseline on the same scenes.

| Question | Measurement |
| --- | --- |
| Are vehicles detected? | Per-class AP and mAP at IoU 0.50:0.95 |
| Do identities persist? | IDF1, HOTA and ID switches |
| Do counts agree? | Absolute error per class and clip, MAE across clips; report zero-count clips separately for relative errors |
| Is speed credible? | MAE against independent calibrated references, by distance zone |
| What is the cost? | Warm-up policy, p50/p95 end-to-end frame latency and FPS at fixed resolution |

Perspective, dropped frames, occlusion and track fragmentation can distort speed or double-count vehicles. A single scene scale is unsuitable for enforcement.

## Checks and licensing

Run `python -B -m m3.replay plan` to check the frame selection without a
dataset or ML packages. See the [reproduction instructions](M3_LITE_EVALUATION.md#reproduction)
for synthetic tests and read-only replay of saved results. The [portable
scorer and timing runner](M3_LITE_EVALUATION.md#portable-tools) require
separate local inputs. The reported measurements predate these adaptations.

The repository has an [MIT license](../LICENSE). Third-party software,
weights and data have separate terms. Review [Ultralytics licensing](https://www.ultralytics.com/license)
(AGPL-3.0 or Enterprise) before distributing or deploying an integrated
application. See [dataset attribution and terms](M3_LITE_EVALUATION.md#data-and-configuration).
