"""Class metrics on confidence-ranked matches. Undefined values use None."""

from dataclasses import dataclass
from math import fsum
from typing import Sequence

from .matching import Match

THRESHOLDS = tuple(i / 100 for i in range(50, 96, 5))
OPERATING_CONFIDENCE = 0.4
OPERATING_IOU = 0.5


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None


def operating_point(matches: Sequence[Match], support: int) -> OperatingPoint:
    tp = sum(m.tp for m in matches)
    return OperatingPoint(
        tp,
        len(matches) - tp,
        support - tp,
        tp / len(matches) if matches else None,
        tp / support if support else None,
    )


def average_precision(matches: Sequence[Match], support: int) -> float | None:
    """101 recall samples, using maximum precision at or above each recall.

    Walking backwards builds the precision envelope. An FP cannot improve the
    envelope at the same recall. Use integer comparisons at recall boundaries.
    """
    if support == 0:
        return None
    tp = sum(m.tp for m in matches)
    envelope = 0.0
    samples = [0.0] * 101
    for rank in range(len(matches), 0, -1):
        if matches[rank - 1].tp:
            envelope = max(envelope, tp / rank)
            # Recall in ((tp-1)/support, tp/support] first reached at this TP.
            low = (tp - 1) * 100 // support + 1
            high = tp * 100 // support
            for j in range(low, high + 1):
                samples[j] = envelope
            tp -= 1
    samples[0] = envelope
    return fsum(samples) / 101


def mean_or_undefined(values: Sequence[float | None]) -> float | None:
    if not values or None in values:
        return None
    return fsum(values) / len(values)
