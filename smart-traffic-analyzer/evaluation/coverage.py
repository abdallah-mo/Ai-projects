"""Diagnostics independent of TP/FP assignment and AP."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .geometry import iou
from .matching import Match
from .metrics import OPERATING_CONFIDENCE, OPERATING_IOU
from .models import DIAGNOSTIC, MAIN, Detection, GroundTruth


@dataclass(frozen=True, slots=True)
class Coverage:
    car: int
    bus: int
    truck: int
    not_detected: int

    @property
    def fraction(self) -> float | None:
        covered = self.car + self.bus + self.truck
        total = covered + self.not_detected
        return covered / total if total else None


def coverage(
    targets: Iterable[GroundTruth], detections: Iterable[Detection]
) -> dict[str, Coverage]:
    """One outcome per diagnostic target. A prediction can cover multiple targets."""
    eligible = defaultdict(list)
    for detection in detections:
        if detection.confidence >= OPERATING_CONFIDENCE and detection.label in (
            *MAIN,
            "truck",
        ):
            eligible[detection.frame].append(detection)
    counts = {label: Counter() for label in DIAGNOSTIC}
    for target in targets:
        if target.label not in counts:
            continue
        best = (OPERATING_IOU, -1.0)
        outcome = "not_detected"
        for detection in eligible[target.frame]:
            rank = (iou(target.box, detection.box), detection.confidence)
            if rank > best:  # Exact ties keep the first occurrence.
                best, outcome = rank, detection.label
        counts[target.label][outcome] += 1
    return {
        label: Coverage(c["car"], c["bus"], c["truck"], c["not_detected"])
        for label, c in counts.items()
    }


def count_diagnostic_fps(
    targets: Iterable[GroundTruth], operating_matches: Iterable[Match]
) -> int:
    """Count each overlapping operating-point FP once, even across multiple boxes."""
    boxes = defaultdict(list)
    for target in targets:
        if target.label in DIAGNOSTIC:
            boxes[target.frame].append(target.box)
    return sum(
        any(
            iou(m.detection.box, box) >= OPERATING_IOU
            for box in boxes[m.detection.frame]
        )
        for m in operating_matches
        if not m.tp
    )
