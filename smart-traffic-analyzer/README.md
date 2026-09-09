# 🚦 Real-time Smart Traffic Analyzer

![CI](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-traffic.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FFDE59)
![DeepSORT](https://img.shields.io/badge/Tracking-DeepSORT-8A2BE2)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

Detect, track, count and measure the speed of vehicles in any video — through an
**interactive Streamlit dashboard** or a **command-line pipeline**.

> Upload a traffic video → watch live bounding boxes with persistent IDs → see
> vehicles counted as they cross a virtual line, with real-time speed estimates
> and density KPIs → download the results as CSV.

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 🎯 | **Vehicle detection** | YOLOv8/v11 (Ultralytics) filtered to cars, motorcycles, buses and trucks (COCO classes 2/3/5/7) |
| 🔖 | **Persistent tracking** | DeepSORT assigns a stable ID to every vehicle, surviving short occlusions (`max_age=30`, `n_init=3`) |
| 🚧 | **Virtual-line counting** | Per-class counts triggered by each track's *bottom-center* crossing a configurable horizontal line — no double counting |
| ⚡ | **Speed estimation** | Frame-to-frame displacement converted to km/h via a calibrable pixels-per-meter scale, smoothed over a rolling window |
| 📊 | **Live KPIs** | Total counted, average speed at the line, and on-screen density — updated every frame |
| 🎛️ | **Interactive dashboard** | Streamlit UI: upload video, tune model / confidence / line position / scene scale from the sidebar, stop mid-analysis |
| 💾 | **CSV export** | One click downloads every crossing event (ID, class, speed) |
| 🖥️ | **CLI pipeline** | Same engine headless: writes an annotated output video + terminal statistics |

## 🧠 How it works

```mermaid
flowchart LR
    A[Video frames] --> B[YOLO detection<br/>vehicles only]
    B --> C[DeepSORT tracker<br/>stable IDs]
    C --> D{Bottom-center<br/>crosses line?}
    D -- yes --> E[Count + record speed]
    D -- no --> F[Continue tracking]
    E --> G[Annotated frame + KPIs]
    F --> G
```

**Counting logic** — a vehicle is counted exactly once, when its bounding-box
bottom-center moves from above to below the virtual line between two frames.
A vehicle sitting still on the line never inflates the count.

**Speed logic** — `speed = (pixel displacement ÷ pixels-per-meter) × fps × 3.6`,
averaged over a 5-frame rolling window to suppress jitter.

## 📦 Installation

Requires **Python 3.10+**.

```bash
git clone https://github.com/abdallah-mo/Ai-projects.git
cd Ai-projects/smart-traffic-analyzer

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

The YOLO weights (`yolov8n.pt` ≈ 6 MB) download automatically on first run.

## 🚀 Usage

### Interactive dashboard (recommended)

```bash
streamlit run app.py
```

Then in your browser:

1. **Upload** a video (.mp4, .avi, .mov, .mkv) from the sidebar
2. Tune the sliders — model size, confidence, line position, scene scale
3. Watch the annotated stream with live KPIs
4. **Download results as CSV** when finished

### Command-line pipeline

```bash
python main.py --video traffic.mp4 --output outputs/annotated.mp4
```

Full options:

| Flag | Default | Description |
|---|---|---|
| `--video` | *(required)* | Input video path |
| `--output` | `outputs/output.mp4` | Annotated output video |
| `--model` | `yolov8n.pt` | Any Ultralytics weights name/path |
| `--confidence` | `0.4` | Detection confidence threshold |
| `--line-y` | `0.6` | Line position as fraction of frame height |
| `--pixel-to-meter` | `10.0` | Scene scale for speed calibration |
| `--device` | auto | e.g. `cpu` or `cuda:0` |
| `--show` | off | Live OpenCV preview window (press `q` to quit) |

## 🗂️ Project structure

```text
smart-traffic-analyzer/
├── app.py               # Streamlit interactive dashboard
├── main.py              # CLI pipeline (argparse)
├── requirements.txt     # Dependencies
├── src/
│   ├── detector.py      # VehicleDetector — YOLO inference, vehicle filtering
│   ├── tracker.py       # VehicleTracker — DeepSORT wrapper
│   └── utils.py         # Line crossing, speed math, frame annotation
└── outputs/             # Runtime artifacts (gitignored)
```

## ⚙️ Tips for good results

- **Line position**: place it where vehicles fully pass (e.g. 0.6 of frame height)
- **Speed accuracy**: calibrate *pixels per meter* against something known in the scene (lane width ≈ 3.5 m)
- **Crowded scenes**: raise confidence (0.5–0.6) to reduce false detections
- **Faster processing**: stick with `yolov8n`; switch to `yolov8m`/`yolo11s` for accuracy

## 🛠️ Tech stack

[Ultralytics YOLOv8/v11](https://docs.ultralytics.com/) ·
[deep-sort-realtime](https://github.com/levan92/deep_sort_realtime) ·
[OpenCV](https://opencv.org/) ·
[Streamlit](https://streamlit.io/) ·
numpy · pandas

---

Part of [Ai-projects](https://github.com/abdallah-mo/Ai-projects) 📁
