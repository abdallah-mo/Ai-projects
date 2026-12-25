"""YOLO-based vehicle detection module.

Wraps an Ultralytics YOLOv8/v11 model and filters raw detections down to
the vehicle categories relevant for traffic analysis, returning them in the
``[([x, y, w, h], confidence, class_id), ...]`` format expected by
``deep-sort-realtime``.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# COCO class ids treated as vehicles.
VEHICLE_CLASS_IDS: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# A single DeepSORT-ready detection: ([x1, y1, w, h], confidence, class_id)
Detection = Tuple[List[int], float, int]


class VehicleDetector:
    """Vehicle-only object detector backed by an Ultralytics YOLO model.

    Args:
        model_path: Path or hub name of the YOLO weights to load
            (e.g. ``"yolov8n.pt"``, ``"yolo11s.pt"``). ``yolov8n`` is used by
            default because it is fast enough for real-time CPU inference.
        confidence: Minimum detection confidence; lower-confidence boxes are
            discarded before tracking.
        device: Torch device override (e.g. ``"cpu"``, ``"cuda:0"``).
            ``None`` lets Ultralytics pick the best available device.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.4,
        device: Optional[str] = None,
    ) -> None:
        if not 0.0 < confidence < 1.0:
            raise ValueError(f"confidence must be in (0, 1), got {confidence}")
        self.confidence: float = confidence
        self.device: Optional[str] = device
        from ultralytics import YOLO

        self.model: YOLO = YOLO(model_path)
        logger.info("Loaded YOLO model '%s' (device=%s)", model_path, device or "auto")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run inference on a BGR frame and return vehicle detections.

        Args:
            frame: BGR image array (OpenCV convention).

        Returns:
            Detections formatted for DeepSORT:
            ``[([x1, y1, w, h], confidence, class_id), ...]``
        """
        results = self.model(
            frame,
            conf=self.confidence,
            classes=list(VEHICLE_CLASS_IDS.keys()),
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or boxes.xyxy is None:
            return detections

        frame_h, frame_w = frame.shape[:2]
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, class_id in zip(xyxy, confidences, class_ids):
            if class_id not in VEHICLE_CLASS_IDS:
                continue
            # Clip to frame bounds and convert xyxy -> xywh as DeepSORT expects.
            cx1 = int(max(0, min(x1, frame_w - 1)))
            cy1 = int(max(0, min(y1, frame_h - 1)))
            width = int(min(x2, frame_w) - cx1)
            height = int(min(y2, frame_h) - cy1)
            if width <= 0 or height <= 0:
                continue
            detections.append(([cx1, cy1, width, height], float(conf), int(class_id)))

        return detections


def class_name(class_id: int) -> str:
    """Return a human-readable name for a COCO vehicle class id."""
    return VEHICLE_CLASS_IDS.get(class_id, f"class_{class_id}")


__all__ = ["VEHICLE_CLASS_IDS", "Detection", "VehicleDetector", "class_name"]
