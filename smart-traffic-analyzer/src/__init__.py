"""Smart Traffic Analyzer core package.

Exposes the detection, tracking, and counting/speed/annotation utilities
used by both the CLI pipeline (``main.py``) and the Streamlit dashboard
(``app.py``).
"""

from src.detector import VehicleDetector
from src.tracker import VehicleTracker
from src.utils import (
    calculate_speed,
    draw_annotations,
    is_crossing_line,
)

__all__ = [
    "VehicleDetector",
    "VehicleTracker",
    "calculate_speed",
    "draw_annotations",
    "is_crossing_line",
]
