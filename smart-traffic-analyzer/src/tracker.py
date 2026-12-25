"""DeepSORT-based multi-object tracking module.

Thin wrapper around ``deep_sort_realtime`` that consumes detector output and
exposes confirmed tracks as simple dictionaries with stable track ids.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence

import numpy as np

from src.detector import Detection

logger = logging.getLogger(__name__)


class VehicleTracker:
    """Persistent multi-vehicle tracker backed by DeepSORT.

    Uses the library's default appearance embedder (MobileNet); its weights
    are downloaded automatically on first initialization and cached.

    Args:
        max_age: Frames a lost track is kept alive before being deleted.
            Higher values tolerate brief occlusions but risk id switches.
        n_init: Consecutive detection hits required before a track becomes
            "confirmed" (i.e. eligible for counting).

    Notes:
        ``max_age=30`` and ``n_init=3`` follow the project specification:
        tracks survive ~1s of occlusion at 30 fps and must be seen in 3
        consecutive frames before being trusted.
    """

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
    ) -> None:
        from deep_sort_realtime.deepsort_tracker import DeepSort

        self.tracker = DeepSort(max_age=max_age, n_init=n_init)
        logger.info(
            "Initialized DeepSORT tracker (max_age=%d, n_init=%d)", max_age, n_init
        )

    def update(
        self, detections: Sequence[Detection], frame: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Advance the tracker by one frame.

        Args:
            detections: Detector output in
                ``[([x1, y1, w, h], confidence, class_id), ...]`` format.
            frame: The current BGR frame (used for appearance embeddings).

        Returns:
            Active *confirmed* tracks as dicts:
            ``{"track_id": int, "bbox": [x1, y1, x2, y2], "class_id": int}``
        """
        raw_tracks = self.tracker.update_tracks(list(detections), frame=frame)

        tracks: List[Dict[str, Any]] = []
        for track in raw_tracks:
            # Unconfirmed (tentative) tracks have no reliable identity yet.
            if not track.is_confirmed():
                continue
            ltrb = track.to_ltrb()
            tracks.append(
                {
                    "track_id": int(track.track_id),
                    "bbox": [float(v) for v in ltrb],
                    "class_id": int(track.det_class),
                }
            )
        return tracks


__all__ = ["VehicleTracker"]
