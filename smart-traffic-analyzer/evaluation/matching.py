"""Frame-local assignment in global per-class confidence order."""

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Iterable

from .geometry import iou, union_fraction
from .models import MAIN, Dataset, Detection, GroundTruth


class IgnorePolicy(Enum):
    UNRESOLVED = "unresolved"
    PROJECT_IGNORE_V1 = "project_ignore_v1"
    OFF = "off"


class UnresolvedIgnorePolicyError(ValueError):
    """The selected sequences contain ignored regions but no policy was chosen."""


def require_policy(data: Dataset, policy: IgnorePolicy) -> None:
    if policy is IgnorePolicy.UNRESOLVED and any(data.clipped_regions.values()):
        raise UnresolvedIgnorePolicyError(
            "Ignored regions present: no exclusion policy approved for this call. "
            "Select project_ignore_v1 or explicitly select off."
        )
    if not isinstance(policy, IgnorePolicy):
        raise ValueError("unsupported ignore policy")


@dataclass(frozen=True, slots=True)
class IgnoreSettings:
    """project_ignore_v1: a project policy, NOT the verified official UA-DETRAC rule."""

    policy: IgnorePolicy
    threshold: float = 0.5
    inclusive: bool = True
    apply_to_gt: bool = True
    _cutoff: Fraction = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.threshold) not in (int, float) or not 0 <= self.threshold <= 1:
            raise ValueError("ignore threshold must be a finite number in [0, 1]")
        if type(self.inclusive) is not bool or type(self.apply_to_gt) is not bool:
            raise ValueError("inclusive and apply_to_gt must be booleans")
        # Preserve decimal boundary semantics: threshold=0.4 means exactly 2/5.
        object.__setattr__(self, "_cutoff", Fraction(str(self.threshold)))

    def removes(self, data: Dataset, record: Detection | GroundTruth) -> bool:
        if self.policy is not IgnorePolicy.PROJECT_IGNORE_V1:
            return False
        if isinstance(record, GroundTruth) and not self.apply_to_gt:
            return False
        regions = data.clipped_regions.get(record.frame[0], ())
        if not regions:
            return False
        fraction = union_fraction(record.box, regions)
        return fraction >= self._cutoff if self.inclusive else fraction > self._cutoff


@dataclass(frozen=True, slots=True)
class Match:
    detection: Detection
    target_id: int | None

    @property
    def tp(self) -> bool:
        return self.target_id is not None


def match_class(
    targets: Iterable[GroundTruth],
    detections: Iterable[Detection],
    label: str,
    threshold: float,
) -> list[Match]:
    """Match one class on already validated inputs. Every call starts with fresh assignments."""
    if label not in MAIN or not 0 < threshold <= 1:
        raise ValueError("invalid matching class or IoU threshold")
    remaining = defaultdict(dict)
    for target in targets:
        if target.label == label:
            remaining[target.frame][target.target_id] = target.box

    # Python's stable sort preserves input order, including for identical predictions.
    ranked = sorted(
        (d for d in detections if d.label == label), key=lambda d: -d.confidence
    )
    matches = []
    for detection in ranked:
        candidates = remaining[detection.frame]
        best_id = None
        best_iou = threshold
        for target_id, box in candidates.items():
            overlap = iou(detection.box, box)
            if overlap > best_iou or (
                overlap == best_iou and (best_id is None or target_id < best_id)
            ):
                best_id, best_iou = target_id, overlap
        if best_id is not None:
            del candidates[best_id]
        matches.append(Match(detection, best_id))
    return matches
