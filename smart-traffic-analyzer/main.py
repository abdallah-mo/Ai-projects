"""Command-line entrypoint for the Real-time Smart Traffic Analyzer.

Runs the full detect -> track -> count/speed pipeline over a video file,
writes an annotated output video, and prints traffic statistics.

Example:
    python main.py --video traffic.mp4 --output outputs/annotated.mp4
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2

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

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("traffic-analyzer")

FOURCC_BY_EXT = {".mp4": "mp4v", ".avi": "XVID", ".mov": "mp4v", ".mkv": "mp4v"}
SPEED_SMOOTHING_WINDOW = 5


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Detect, track, count and estimate speeds of vehicles in a video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", required=True, help="Path to the input video file")
    parser.add_argument(
        "--output", default="outputs/output.mp4", help="Annotated output video path"
    )
    parser.add_argument(
        "--model", default="yolov8n.pt", help="YOLO model weights (path or hub name)"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.4, help="Detection confidence threshold"
    )
    parser.add_argument(
        "--line-y",
        type=float,
        default=0.6,
        help="Virtual line position as a fraction of frame height (0-1)",
    )
    parser.add_argument(
        "--pixel-to-meter",
        type=float,
        default=10.0,
        help="Scene scale in pixels per meter (used for speed estimation)",
    )
    parser.add_argument(
        "--device", default=None, help="Torch device, e.g. 'cpu' or 'cuda:0'"
    )
    parser.add_argument(
        "--show", action="store_true", help="Display frames in an OpenCV preview window"
    )
    return parser.parse_args(argv)


def open_writer(path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Create a VideoWriter whose codec matches the output extension."""
    fourcc = FOURCC_BY_EXT.get(Path(path).suffix.lower(), "mp4v")
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*fourcc), max(fps, 1.0), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"Failed to open VideoWriter for '{path}' ({width}x{height} @ {fps:.1f}fps)"
        )
    return writer


def print_summary(
    counts: Counter,
    crossing_speeds: List[float],
    elapsed: float,
    frames: int,
    fps: float,
) -> None:
    """Log final statistics to the terminal."""
    logger.info("=" * 56)
    logger.info("ANALYSIS COMPLETE")
    logger.info("-" * 56)
    for name, count in sorted(counts.items()):
        logger.info("  %-12s %4d vehicles", name, count)
    logger.info("  %-12s %4d vehicles", "TOTAL", sum(counts.values()))
    if crossing_speeds:
        avg = sum(crossing_speeds) / len(crossing_speeds)
        logger.info(
            "  Avg speed at line : %5.1f km/h  (max %.1f km/h)",
            avg,
            max(crossing_speeds),
        )
    wall_fps = frames / elapsed if elapsed > 0 else 0.0
    logger.info(
        "  Processed %d frames in %.1fs (pipeline %.1f FPS | source %.1f FPS)",
        frames,
        elapsed,
        wall_fps,
        fps,
    )
    logger.info("=" * 56)


def run(args: argparse.Namespace) -> int:
    """Execute the full detection/tracking/counting pipeline on the input video."""
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        logger.error("Cannot open video file: %s", args.video)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        logger.error("Video contains no readable frames: %s", args.video)
        cap.release()
        return 1

    height, width = frame.shape[:2]
    line_y_px = float(max(1, min(int(args.line_y * height), height - 2)))

    detector = VehicleDetector(
        model_path=args.model, confidence=args.confidence, device=args.device
    )
    tracker = VehicleTracker()
    writer = open_writer(args.output, fps, width, height)

    # Per-track state keyed by track id.
    prev_centers: Dict[int, tuple] = {}
    prev_bottoms: Dict[int, tuple] = {}
    speed_history: Dict[int, deque] = defaultdict(
        lambda: deque(maxlen=SPEED_SMOOTHING_WINDOW)
    )
    crossed_ids: Set[int] = set()
    counts: Counter = Counter()
    crossing_speeds: List[float] = []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    logger.info(
        "Input %dx%d @ %.1f FPS (%d frames) | line_y=%dpx (%.0f%%)",
        width,
        height,
        fps,
        total_frames,
        line_y_px,
        args.line_y * 100,
    )

    start_time = time.perf_counter()
    frame_idx = 0

    try:
        while frame is not None:
            detections = detector.detect(frame)
            tracks = tracker.update(detections, frame)

            annotated_tracks = []
            for track in tracks:
                tid = track["track_id"]
                curr_c = center(track["bbox"])
                curr_b = bottom_center(track["bbox"])

                # Speed: displacement of the bbox center over one frame interval.
                speed_kmh = calculate_speed(
                    prev_centers.get(tid), curr_c, fps, args.pixel_to_meter
                )
                track["speed_kmh"] = smooth_speed(speed_history[tid], speed_kmh)

                # Counting: bottom-center crossing the virtual line (downward).
                if tid not in crossed_ids and is_crossing_line(
                    prev_bottoms.get(tid), curr_b, line_y_px, direction="down"
                ):
                    crossed_ids.add(tid)
                    name = class_name(track["class_id"])
                    counts[name] += 1
                    crossing_speeds.append(track["speed_kmh"])
                    logger.info(
                        "Counted #%d (%s) at %.1f km/h", tid, name, track["speed_kmh"]
                    )

                prev_centers[tid] = curr_c
                prev_bottoms[tid] = curr_b
                annotated_tracks.append(track)

            # Drop state of tracks the tracker no longer reports.
            active_ids = {t["track_id"] for t in tracks}
            for stale in set(prev_centers) - active_ids:
                prev_centers.pop(stale, None)
                prev_bottoms.pop(stale, None)
                speed_history.pop(stale, None)

            annotated_frame = draw_annotations(
                frame, annotated_tracks, crossed_ids, counts, line_y_px
            )
            writer.write(annotated_frame)

            if args.show:
                cv2.imshow("Smart Traffic Analyzer", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Preview closed by user (q).")
                    break

            frame_idx += 1
            if frame_idx % 50 == 0:
                done_pct = 100.0 * frame_idx / total_frames if total_frames else 0.0
                logger.info(
                    "Frame %d/%s (%.0f%%) | counted=%d",
                    frame_idx,
                    total_frames or "?",
                    done_pct,
                    sum(counts.values()),
                )

            ok, frame = cap.read()
    finally:
        elapsed = time.perf_counter() - start_time
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print_summary(counts, crossing_speeds, elapsed, frame_idx, fps)
    logger.info("Output video saved to: %s", args.output)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
