"""Interactive Streamlit dashboard for the Real-time Smart Traffic Analyzer.

Upload a video, tune detection/tracking parameters in the sidebar, and watch
the annotated stream with live KPIs (counted vehicles, average estimated
speed, current on-screen density).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict, deque
from typing import Dict, Optional, Set

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.detector import VehicleDetector, class_name
from src.tracker import VehicleTracker
from src.utils import (
    bottom_center,
    calculate_speed,
    center,
    draw_annotations,
    is_crossing_line,
    smooth_speed,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("traffic-analyzer.app")

MODEL_CHOICES = {
    "yolov8n (fastest)": "yolov8n.pt",
    "yolov8s (balanced)": "yolov8s.pt",
    "yolov8m (accurate)": "yolov8m.pt",
    "yolo11n (fastest v11)": "yolo11n.pt",
    "yolo11s (balanced v11)": "yolo11s.pt",
}
SPEED_SMOOTHING_WINDOW = 5

st.set_page_config(
    page_title="Real-time Smart Traffic Analyzer",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_detector(model_path: str, confidence: float) -> VehicleDetector:
    """Load and cache the YOLO detector so it is reused across reruns."""
    return VehicleDetector(model_path=model_path, confidence=confidence)


def render_sidebar() -> Optional[dict]:
    """Build the sidebar controls and return their values."""
    with st.sidebar:
        st.header("⚙️ Configuration")
        uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

        model_label = st.selectbox(
            "YOLO model size", list(MODEL_CHOICES.keys()), index=0
        )
        confidence = st.slider(
            "Detection confidence",
            min_value=0.05,
            max_value=0.95,
            value=0.4,
            step=0.05,
            help="Lower = more detections (noisier), higher = fewer but more certain.",
        )
        line_frac = st.slider(
            "Virtual counting line position (line_y)",
            0.1,
            0.9,
            0.6,
            0.05,
            help="Horizontal line, as a fraction of the frame height.",
        )
        pixel_to_meter = st.number_input(
            "Scene scale (pixels per meter)",
            min_value=0.5,
            value=10.0,
            step=0.5,
            help="Calibrate so speeds look realistic for your camera angle.",
        )
        stop_requested = st.checkbox("⏹ Stop analysis", value=False)
    if uploaded is None:
        return None
    return {
        "uploaded": uploaded,
        "model": MODEL_CHOICES[model_label],
        "confidence": confidence,
        "line_frac": line_frac,
        "pixel_to_meter": pixel_to_meter,
        "stop": stop_requested,
    }


def analyze_video(config: dict) -> None:
    """Stream the uploaded video through the pipeline, rendering live KPIs."""
    # Persist upload to disk so OpenCV can read it.
    suffix = os.path.splitext(config["uploaded"].name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(config["uploaded"].getvalue())
        video_path = tmp.name

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Could not open the uploaded video.")
        os.unlink(video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    prev_centers: Dict[int, tuple] = {}
    prev_bottoms: Dict[int, tuple] = {}
    speed_history: Dict[int, deque] = defaultdict(
        lambda: deque(maxlen=SPEED_SMOOTHING_WINDOW)
    )
    crossed_ids: Set[int] = set()
    counts: Counter = Counter()
    crossing_speeds = []  # (track_id, class, km/h) captured at crossing time

    detector = load_detector(config["model"], config["confidence"])
    tracker = VehicleTracker()

    frame_slot = st.empty()
    progress = st.progress(0.0, text="Starting analysis...")
    col_counted, col_speed, col_density = st.columns(3)
    kpi_counted = col_counted.empty()
    kpi_speed = col_speed.empty()
    kpi_density = col_density.empty()

    start_time = time.perf_counter()
    frame_idx, active_tracks = 0, 0

    try:
        ok, frame = cap.read()
        height, width = frame.shape[:2] if ok else (720, 1280)
        line_y_px = float(max(1, min(int(config["line_frac"] * height), height - 2)))

        while ok:
            if config["stop"]:
                st.warning("Analysis stopped by user.")
                break

            detections = detector.detect(frame)
            tracks = tracker.update(detections, frame)

            annotated_tracks = []
            for track in tracks:
                tid = track["track_id"]
                curr_c = center(track["bbox"])
                curr_b = bottom_center(track["bbox"])

                speed_kmh = calculate_speed(
                    prev_centers.get(tid), curr_c, fps, config["pixel_to_meter"]
                )
                track["speed_kmh"] = smooth_speed(speed_history[tid], speed_kmh)

                if tid not in crossed_ids and is_crossing_line(
                    prev_bottoms.get(tid), curr_b, line_y_px
                ):
                    crossed_ids.add(tid)
                    counts[class_name(track["class_id"])] += 1
                    crossing_speeds.append(
                        (tid, class_name(track["class_id"]), track["speed_kmh"])
                    )

                prev_centers[tid] = curr_c
                prev_bottoms[tid] = curr_b
                annotated_tracks.append(track)

            active_tracks = len(tracks)
            active_ids = {t["track_id"] for t in tracks}
            for stale in set(prev_centers) - active_ids:
                prev_centers.pop(stale, None)
                prev_bottoms.pop(stale, None)
                speed_history.pop(stale, None)

            # Render annotated frame + KPIs.
            rgb_frame = cv2.cvtColor(
                draw_annotations(
                    frame, annotated_tracks, crossed_ids, counts, line_y_px
                ),
                cv2.COLOR_BGR2RGB,
            )
            frame_slot.image(rgb_frame, channels="RGB", width="stretch")

            total = sum(counts.values())
            avg_speed = (
                sum(s for _, _, s in crossing_speeds) / len(crossing_speeds)
                if crossing_speeds
                else 0.0
            )
            kpi_counted.metric("🚗 Total Cars Counted", f"{total}")
            kpi_speed.metric("⚡ Avg Estimated Speed", f"{avg_speed:.1f} km/h")
            kpi_density.metric("🛣️ Current Density", f"{active_tracks} vehicles")

            frame_idx += 1
            if total_frames:
                progress.progress(
                    min(frame_idx / total_frames, 1.0),
                    text=f"Processing frame {frame_idx}/{total_frames}",
                )
            ok, frame = cap.read()
    finally:
        elapsed = time.perf_counter() - start_time
        cap.release()
        try:
            os.unlink(video_path)
        except OSError:
            pass

    progress.progress(1.0, text=f"Done — {frame_idx} frames in {elapsed:.1f}s")
    st.subheader(f"📊 Session summary ({sum(counts.values())} vehicles counted)")

    if crossing_speeds:
        df = pd.DataFrame(
            crossing_speeds, columns=["Track ID", "Class", "Speed (km/h)"]
        )
        st.dataframe(df, width="stretch")
        st.download_button(
            "Download results as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="traffic_results.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "No vehicles crossed the counting line yet — try lowering the line or the confidence threshold."
        )


def main() -> None:
    st.title("🚦 Real-time Smart Traffic Analyzer")
    st.caption(
        "Vehicle detection • tracking • virtual-line counting • speed estimation"
    )

    config = render_sidebar()
    if config is None:
        st.info("👈 Upload a video (.mp4, .avi, .mov, .mkv) from the sidebar to begin.")
        st.image(_placeholder_bytes(), width="stretch")
        return

    analyze_video(config)


def _placeholder_bytes() -> bytes:
    """Render a simple placeholder image telling users to upload a video."""
    img = np.full((300, 900, 3), 245, dtype=np.uint8)
    cv2.putText(
        img,
        "Upload a video to start analysis",
        (90, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (120, 120, 120),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not ok:
        raise RuntimeError("Failed to encode placeholder image")
    return buf.tobytes()


if __name__ == "__main__":
    if st.runtime.exists():
        main()
    else:
        from streamlit.web import cli as stcli

        sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
        sys.exit(stcli.main())
