"""Counting, speed-estimation, and annotation utilities.

Pure OpenCV/numpy helpers shared by the CLI pipeline and the Streamlit
dashboard. This module must stay framework-free (no streamlit imports).
"""

from __future__ import annotations

import math
from typing import Any, Deque, Dict, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from src.detector import class_name

# BGR colors used when drawing per-class bounding boxes.
CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    2: (80, 220, 60),  # car        -> green-ish
    3: (255, 120, 0),  # motorcycle -> blue-ish
    5: (30, 160, 255),  # bus        -> orange
    7: (60, 60, 230),  # truck      -> red
}

CROSSED_COLOR: Tuple[int, int, int] = (0, 255, 255)  # yellow for counted vehicles
LINE_COLOR: Tuple[int, int, int] = (0, 215, 255)  # warm yellow virtual line
HUD_BG_COLOR: Tuple[int, int, int] = (30, 30, 30)
HUD_FG_COLOR: Tuple[int, int, int] = (255, 255, 255)

FONT = cv2.FONT_HERSHEY_SIMPLEX

Point = Tuple[float, float]
Track = Dict[str, Any]


def bottom_center(bbox: Sequence[float]) -> Point:
    """Return the bottom-center point of an ``[x1, y1, x2, y2]`` bbox."""
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def center(bbox: Sequence[float]) -> Point:
    """Return the center point of an ``[x1, y1, x2, y2]`` bbox."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def is_crossing_line(
    prev_pos: Optional[Point],
    curr_pos: Optional[Point],
    line_y: float,
    direction: str = "down",
) -> bool:
    """Check whether a tracked point crossed a horizontal line between frames.

    The point of interest is typically the *bottom-center* of a vehicle's
    bounding box (its contact point with the road).

    Args:
        prev_pos: Point ``(x, y)`` in the previous frame; ``None`` if the
            track is new.
        curr_pos: Point ``(x, y)`` in the current frame.
        line_y: Y coordinate of the horizontal virtual counting line.
        direction: ``"down"`` counts only top->bottom crossings,
            ``"up"`` only bottom->top, ``"both"`` either way.

    Returns:
        ``True`` only on a genuine frame-boundary crossing, so a vehicle
        sitting still on the line does not inflate the count.
    """
    if prev_pos is None or curr_pos is None:
        return False

    prev_above = prev_pos[1] <= line_y
    curr_above = curr_pos[1] <= line_y

    if direction == "down":
        return prev_above and not curr_above
    if direction == "up":
        return not prev_above and curr_above
    if direction == "both":
        return prev_above != curr_above
    raise ValueError(f"direction must be 'down', 'up' or 'both', got {direction!r}")


def calculate_speed(
    prev_pos: Optional[Point],
    curr_pos: Optional[Point],
    fps: float,
    pixel_to_meter_ratio: float,
) -> float:
    """Estimate a vehicle's speed from its displacement between two frames.

    Args:
        prev_pos: Track center ``(x, y)`` in the previous frame.
        curr_pos: Track center ``(x, y)`` in the current frame.
        fps: Video frame rate (frames per second).
        pixel_to_meter_ratio: Scene scale in *pixels per meter*.

    Returns:
        Approximate speed in km/h. Returns zero for a missing point.
        Known positions require a positive finite frame rate and scale.
    """
    if prev_pos is None or curr_pos is None:
        return 0.0
    if not all(math.isfinite(x) and x > 0 for x in (fps, pixel_to_meter_ratio)):
        raise ValueError("fps and pixel_to_meter_ratio must be positive")

    displacement_px = math.hypot(curr_pos[0] - prev_pos[0], curr_pos[1] - prev_pos[1])
    displacement_m = displacement_px / pixel_to_meter_ratio
    speed_mps = displacement_m * fps
    return speed_mps * 3.6


def smooth_speed(history: Deque[float], new_speed: float, window: int = 5) -> float:
    """Append ``new_speed`` to a bounded history and return its rolling mean."""
    if window < 1:
        raise ValueError("window must be positive")
    history.append(new_speed)
    while len(history) > window:
        history.popleft()
    return sum(history) / len(history)


def draw_dashed_line(
    frame: np.ndarray,
    start: Point,
    end: Point,
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_length: int = 18,
    gap_length: int = 12,
) -> None:
    """Draw a dashed straight segment in-place on ``frame``."""
    x1, y1 = start
    x2, y2 = end
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    travelled = 0.0
    while travelled < length:
        seg_start = (int(x1 + ux * travelled), int(y1 + uy * travelled))
        seg_end_x = x1 + ux * min(travelled + dash_length, length)
        seg_end_y = y1 + uy * min(travelled + dash_length, length)
        seg_end = (int(seg_end_x), int(seg_end_y))
        cv2.line(frame, seg_start, seg_end, color, thickness, cv2.LINE_AA)
        travelled += dash_length + gap_length


def _draw_hud(
    frame: np.ndarray,
    vehicle_counts: Mapping[str, int],
    active_tracks: int,
) -> None:
    """Draw the live counter panel (top-left corner) onto ``frame``."""
    lines = ["LIVE COUNT"]
    total = 0
    for name, count in sorted(vehicle_counts.items()):
        lines.append(f"  {name:<10s} {count:>4d}")
        total += count
    lines.append(f"  {'TOTAL':<10s} {total:>4d}")
    lines.append(f"on screen: {active_tracks}")

    padding, line_h, font_scale, thickness = 10, 22, 0.52, 1
    panel_w = max(
        190,
        int(max(cv2.getTextSize(t, FONT, font_scale, thickness)[0][0] for t in lines))
        + 2 * padding,
    )
    panel_h = padding * 2 + line_h * len(lines)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), HUD_BG_COLOR, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, dst=frame)

    for i, text in enumerate(lines):
        pos = (padding, padding + line_h * (i + 1) - 8)
        cv2.putText(
            frame, text, pos, FONT, font_scale, HUD_FG_COLOR, thickness, cv2.LINE_AA
        )


def draw_annotations(
    frame: np.ndarray,
    tracks: Sequence[Track],
    crossed_ids: Set[int],
    vehicle_counts: Mapping[str, int],
    line_y: float,
) -> np.ndarray:
    """Annotate a frame with boxes, ids, speeds, the virtual line, and counters.

    Args:
        frame: BGR frame (modified copy is returned).
        tracks: Tracker output — dicts with ``track_id``, ``bbox``,
            ``class_id``, and optionally ``speed_kmh``.
        crossed_ids: Track ids that have already been counted.
        vehicle_counts: Mapping of vehicle class name -> crossing count.
        line_y: Y coordinate (pixels) of the horizontal virtual line.

    Returns:
        The annotated frame.
    """
    annotated = np.ascontiguousarray(frame)

    # Virtual counting line with a small arrow hinting the count direction.
    width = annotated.shape[1]
    draw_dashed_line(annotated, (20, line_y), (width - 20, line_y), LINE_COLOR, 2)
    mid_x = width // 2
    cv2.arrowedLine(
        annotated,
        (mid_x, int(line_y) - 14),
        (mid_x, int(line_y) + 14),
        LINE_COLOR,
        2,
        tipLength=0.35,
    )

    for track in tracks:
        track_id: int = track["track_id"]
        x1, y1, x2, y2 = (int(v) for v in track["bbox"])
        was_counted = track_id in crossed_ids
        color = (
            CROSSED_COLOR
            if was_counted
            else CLASS_COLORS.get(track["class_id"], HUD_FG_COLOR)
        )

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"ID {track_id} {class_name(track['class_id'])}"
        speed_kmh = track.get("speed_kmh")
        if speed_kmh is not None:
            label += f" {speed_kmh:.0f} km/h"
        if was_counted:
            label += " [counted]"

        (tw, th), baseline = cv2.getTextSize(label, FONT, 0.45, 1)
        top = max(y1 - th - baseline - 6, 0)
        cv2.rectangle(
            annotated,
            (x1, top),
            (x1 + tw + 6, top + th + baseline + 4),
            HUD_BG_COLOR,
            -1,
        )
        cv2.putText(
            annotated, label, (x1 + 3, top + th + 2), FONT, 0.45, color, 1, cv2.LINE_AA
        )

    _draw_hud(annotated, vehicle_counts, len(tracks))
    return annotated


__all__ = [
    "CLASS_COLORS",
    "bottom_center",
    "calculate_speed",
    "center",
    "draw_annotations",
    "draw_dashed_line",
    "is_crossing_line",
    "smooth_speed",
]
