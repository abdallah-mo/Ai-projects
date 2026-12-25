# Smart Traffic Analyzer

[![Traffic geometry](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-traffic.yml/badge.svg)](https://github.com/abdallah-mo/Ai-projects/actions/workflows/ci-traffic.yml)

Study vehicle crossings in fixed-camera video using a CLI (`main.py`) or Streamlit dashboard (`app.py`). This public baseline demonstrates the pipeline. Accuracy and throughput are unverified.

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

## Offline geometry demo

From this directory in a fresh Python 3.11 environment:

```sh
python -m pip install numpy opencv-python pytest
python -m pytest tests -q
python -c "from src.utils import calculate_speed; print(calculate_speed((0,0),(3,4),20,10))"
```

Expected: `36.0` km/h. Five pixels per frame at 20 FPS and **10 pixels per metre** give 10 m/s. Calibrate using a known distance at road level. The CLI uses `--pixel-to-meter` for this scale and `--line-y` for relative line height. In image coordinates y increases downward. Downward crossings move from y ≤ line to y > line. A stationary point on the line adds nothing.

`src/detector.py` filters cars, motorcycles, buses and trucks. `src/tracker.py` associates detections. `src/utils.py` handles geometry and drawing. Full video use requires `requirements.txt`, a rights-cleared video, compatible weights and a review of [Ultralytics licensing](https://www.ultralytics.com/license). Tests instantiate neither detector nor tracker. MIT covers original repository code; other software, footage and weights retain their own terms.

## Evaluation plan

Freeze the code revision, model checksum, thresholds, line, camera scale, device and frame sampling. Hold out complete camera scenes and independently label boxes, persistent identities and crossing events. Compare against a fixed detector and tracker baseline on the same scenes.

| Question | Measurement |
| --- | --- |
| Are vehicles detected? | Per-class AP and mAP at IoU 0.50:0.95 |
| Do identities persist? | IDF1, HOTA and ID switches |
| Do counts agree? | Absolute error per class and clip, MAE across clips; report zero-count clips separately for relative errors |
| Is speed credible? | MAE against independent calibrated references, by distance zone |
| What is the cost? | Warm-up policy, p50/p95 end-to-end frame latency and FPS at fixed resolution |

Perspective, dropped frames, occlusion and track fragmentation can distort speed or double-count vehicles. A single scene scale is unsuitable for enforcement. No benchmark numbers are claimed.
