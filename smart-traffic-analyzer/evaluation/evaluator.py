"""Public entry point for scoring supplied records; no model or image dependencies."""

from dataclasses import dataclass
from typing import Iterable

from .coverage import Coverage, count_diagnostic_fps, coverage
from .matching import IgnorePolicy, IgnoreSettings, match_class, require_policy
from .metrics import (
    OPERATING_CONFIDENCE,
    OPERATING_IOU,
    THRESHOLDS,
    OperatingPoint,
    average_precision,
    mean_or_undefined,
    operating_point,
)
from .models import MAIN, XML_CLASSES, Dataset, Detection, FrameKey, GroundTruth


@dataclass(frozen=True)
class ClassResult:
    support: int
    operating: OperatingPoint
    ap_by_iou: dict[float, float | None]

    @property
    def ap50(self) -> float | None:
        return self.ap_by_iou[0.5]

    @property
    def ap50_95(self) -> float | None:
        return mean_or_undefined(list(self.ap_by_iou.values()))


@dataclass(frozen=True)
class Result:
    frames: int
    classes: dict[str, ClassResult]
    map50: float | None
    map50_95: float | None
    coverage: dict[str, Coverage]
    unmatched_overlapping_van_or_others: int
    clipped_targets: int
    clipped_detections: int
    clipped_regions: int
    ignore_settings: IgnoreSettings
    ignored_detections: int
    ignored_ground_truth: dict[str, int]
    ignored_detections_would_match: int
    warnings: tuple[str, ...]


def _would_match(
    targets: list[GroundTruth], original: list[Detection], removed: set[Detection]
) -> int:
    """Replay the complete ranking against retained GT, independently of scoring."""
    if not removed:
        return 0
    return sum(
        match.tp and match.detection in removed
        for label in MAIN
        for match in match_class(targets, original, label, OPERATING_IOU)
    )


def evaluate(
    data: Dataset,
    detections: Iterable[Detection],
    *,
    frame_keys: Iterable[FrameKey] | None = None,
    ignore_policy: IgnorePolicy | str | None = IgnorePolicy.UNRESOLVED,
    threshold: float = 0.5,
    inclusive: bool = True,
    apply_to_gt: bool = True,
) -> Result:
    """Choose 'project_ignore_v1' or 'off' explicitly when regions are present.

    threshold, inclusive and apply_to_gt configure only the project policy.
    The IoU and operating confidence thresholds are independent of these options.
    """
    selected = data if frame_keys is None else data.subset(frozenset(frame_keys))
    policy = (
        IgnorePolicy.UNRESOLVED
        if ignore_policy is None
        else IgnorePolicy(ignore_policy)
    )
    require_policy(selected, policy)
    settings = IgnoreSettings(policy, threshold, inclusive, apply_to_gt)

    targets = []
    ignored_gt = dict.fromkeys(XML_CLASSES, 0)
    for target in selected.targets:
        if settings.removes(selected, target):
            ignored_gt[target.label] += 1
        else:
            targets.append(target)

    original = []
    predictions = []
    removed = set()
    for d in detections:
        if d.frame not in data.frames:
            raise ValueError(f"unknown detection frame: {d.frame}")
        if d.frame in selected.frames:
            original.append(d)
            if settings.removes(selected, d):
                # Identical records share a decision. Keep multiplicity in the lists.
                removed.add(d)
            else:
                predictions.append(d)

    operating_predictions = [
        d for d in predictions if d.confidence >= OPERATING_CONFIDENCE
    ]
    operating_matches = []
    classes = {}
    warnings = []
    for label in MAIN:
        support = sum(t.label == label for t in targets)
        matches = match_class(targets, operating_predictions, label, OPERATING_IOU)
        operating_matches.extend(matches)
        scores = {
            threshold: average_precision(
                match_class(targets, predictions, label, threshold), support
            )
            for threshold in THRESHOLDS
        }
        classes[label] = ClassResult(support, operating_point(matches, support), scores)
        if not support:
            warnings.append(
                f"{label}: no ground truth; recall, AP and two-class mAP undefined"
            )
        if not matches:
            warnings.append(
                f"{label}: no operating-point predictions; precision undefined"
            )

    diagnostics = coverage(targets, predictions)
    for label, group in diagnostics.items():
        if group.fraction is None:
            warnings.append(f"{label}: no targets; coverage undefined")
    return Result(
        frames=len(selected.frames),
        classes=classes,
        map50=mean_or_undefined([classes[c].ap50 for c in MAIN]),
        map50_95=mean_or_undefined([classes[c].ap50_95 for c in MAIN]),
        coverage=diagnostics,
        unmatched_overlapping_van_or_others=count_diagnostic_fps(
            targets, operating_matches
        ),
        clipped_targets=selected.clipped_target_count,
        clipped_detections=sum(d.original != d.box for d in original),
        clipped_regions=selected.clipped_region_count,
        ignore_settings=settings,
        ignored_detections=len(original) - len(predictions),
        ignored_ground_truth=ignored_gt,
        ignored_detections_would_match=_would_match(targets, original, removed),
        warnings=tuple(warnings),
    )
