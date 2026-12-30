"""Synthetic checks for project_ignore_v1, a project policy, NOT the verified official UA-DETRAC rule."""

from fractions import Fraction
from itertools import combinations

import pytest

from ..evaluator import evaluate
from ..geometry import Box, union_fraction
from ..matching import IgnorePolicy, UnresolvedIgnorePolicyError
from ..metrics import OperatingPoint
from ..models import Dataset
from .examples import K2, OTHER, REGION, A, B, C, D, K, gt, pred

POLICY = "project_ignore_v1"
HALF = Box(15, 0, 25, 10)
STRIP = Box(0, 0, 4, 10)


def single(targets, detections, regions=(REGION,), **options):
    data = Dataset(frozenset([K]), tuple(targets), {"S1": regions})
    return evaluate(data, detections, ignore_policy=POLICY, **options)


def test_T77_full_removal_before_ranking():
    assert union_fraction(A, [REGION]) == 1
    result = single([gt(B)], [pred(A, 1), pred(B, 0.8)])
    assert result.ignored_detections == 1
    assert result.classes["car"].operating == OperatingPoint(1, 0, 0, 1, 1)
    assert result.classes["car"].ap50_95 == 1
    assert result.ignore_settings.policy is IgnorePolicy.PROJECT_IGNORE_V1


def test_T78_inclusive_half():
    assert union_fraction(HALF, [REGION]) == Fraction(1, 2)
    result = single([], [pred(HALF)])
    assert result.ignored_detections == 1
    assert result.classes["car"].operating.fp == 0


def test_T79_just_below_half():
    box = Box(15 + 1 / 64, 0, 25 + 1 / 64, 10)
    assert union_fraction(box, [REGION]) == Fraction(319, 640)
    result = single([], [pred(box)])
    assert result.ignored_detections == 0
    assert result.classes["car"].operating.fp == 1


def test_T80_overlapping_union_once():
    regions = (A, C)
    boxes = [Box(0, 0, width, 10) for width in (15, 30, 31)]
    assert [union_fraction(b, regions) for b in boxes] == [
        1,
        Fraction(1, 2),
        Fraction(15, 31),
    ]
    for box, removed in zip(boxes, (1, 1, 0)):
        result = single([], [pred(box)], regions)
        assert result.ignored_detections == removed
        assert result.classes["car"].operating.fp == 1 - removed


def test_T81_y_overlap_gaps_and_duplicate_regions():
    regions = (Box(0, 0, 6, 4), Box(2, 2, 8, 6), Box(2, 8, 8, 10))
    assert union_fraction(A, regions + regions[::-1]) == Fraction(52, 100)
    assert single([], [pred()], regions).ignored_detections == 1


def test_T82_other_sequence_unaffected():
    data = Dataset(frozenset([K, OTHER]), (gt(), gt(key=OTHER)), {"S1": (REGION,)})
    result = evaluate(data, [pred(), pred(key=OTHER)], ignore_policy=POLICY)
    assert result.ignored_detections == result.ignored_ground_truth["car"] == 1
    assert result.classes["car"].operating == OperatingPoint(1, 0, 0, 1, 1)
    assert result.ignored_detections_would_match == 0


def test_T83_removed_gt_per_class_excluded_from_support_and_coverage():
    targets = [
        gt(A, label, i) for i, label in enumerate(("car", "bus", "van", "others"), 1)
    ]
    result = single(targets + [gt(B, tid=5)], [pred(B)])
    assert result.ignored_ground_truth == {"car": 1, "bus": 1, "van": 1, "others": 1}
    assert result.classes["car"].support == 1
    assert result.classes["car"].operating == OperatingPoint(1, 0, 0, 1, 1)
    assert result.classes["car"].ap50 == 1
    assert result.classes["bus"].support == result.classes["bus"].operating.fn == 0
    assert result.classes["bus"].ap50 is None
    assert all(group.fraction is None for group in result.coverage.values())


def test_T84_strict_and_gt_switch():
    strict = single([gt(HALF)], [pred(HALF)], inclusive=False)
    assert strict.ignored_detections == strict.ignored_ground_truth["car"] == 0
    assert strict.classes["car"].operating.tp == 1
    kept_gt = single([gt(HALF)], [pred(HALF)], apply_to_gt=False)
    assert kept_gt.ignored_detections == 1
    assert kept_gt.ignored_ground_truth["car"] == 0
    assert kept_gt.classes["car"].operating == OperatingPoint(0, 0, 1, None, 0)
    assert kept_gt.classes["car"].ap50 == 0
    assert kept_gt.ignored_detections_would_match == 1


def test_T85_threshold_and_explicit_off():
    data = Dataset(frozenset([K]), (gt(),), {"S1": (REGION,)})
    off = evaluate(data, [pred()], ignore_policy="off")
    assert off.ignored_detections == sum(off.ignored_ground_truth.values()) == 0
    assert off.classes["car"].operating.tp == 1
    low = single([gt()], [pred()], (STRIP,), threshold=0.25)
    high = single([gt()], [pred()], (STRIP,), threshold=0.75)
    assert low.ignored_ground_truth["car"] == low.ignored_detections == 1
    assert high.ignored_ground_truth["car"] == high.ignored_detections == 0
    assert high.classes["car"].operating.tp == 1


def test_T86_would_match_replays_one_to_one_without_changing_scores():
    # A is retained (40%); D is removed (80%). IoU(A,D) = 0.5.
    duplicate = pred(D, 0.3)
    removed = [duplicate, duplicate, pred(D, 1, "bus")]
    result = single([gt()], removed, (STRIP,))
    assert result.ignored_detections == 3
    assert result.ignored_detections_would_match == 1
    assert result.classes["car"].operating.fn == 1
    assert result.classes["car"].ap50 == 0
    # A retained prediction competes in the replay, at its original rank.
    for confidence, expected in ((0.2, 1), (0.9, 0)):
        kept = [pred(A, confidence)]
        replay = single([gt()], removed + kept, (STRIP,))
        baseline = single([gt()], kept, (STRIP,))
        assert replay.ignored_detections_would_match == expected
        assert replay.classes == baseline.classes
        assert replay.classes["car"].ap50_95 == 1


def test_T87_all_prediction_classes_filtered_before_coverage():
    targets = [gt(A, "van"), gt(A, "others", 2)]
    predictions = [
        pred(D, label=label) for label in ("car", "bus", "truck", "motorcycle")
    ]
    result = single(targets, predictions, (STRIP,))
    assert result.ignored_detections == 4
    assert (
        result.ignored_detections_would_match
        == result.unmatched_overlapping_van_or_others
        == 0
    )
    assert all(c.operating.fp == 0 for c in result.classes.values())
    assert all(
        c.fraction == 0 and c.not_detected == 1 for c in result.coverage.values()
    )


def test_T88_clipped_denominators_and_region():
    raw = Box(950, 530, 970, 550)
    region = Box(945, 525, 955, 550)
    result = single([gt(raw)], [pred(raw)], (region,))
    assert (
        result.clipped_targets
        == result.clipped_detections
        == result.clipped_regions
        == 1
    )
    assert result.ignored_ground_truth["car"] == result.ignored_detections == 1
    assert result.ignored_detections_would_match == 0


def test_T89_subset_with_active_policy():
    data = Dataset(
        frozenset([K, K2, OTHER]),
        (gt(), gt(key=K2), gt(key=OTHER)),
        {"S1": (REGION,), "S2": (STRIP,)},
    )
    subset = evaluate(
        data,
        [pred(), pred(key=K2), pred(D, key=OTHER)],
        frame_keys=[K, OTHER],
        ignore_policy=IgnorePolicy.PROJECT_IGNORE_V1,
    )
    only = Dataset(frozenset([K, OTHER]), (gt(), gt(key=OTHER)), data.regions)
    assert subset == evaluate(only, [pred(), pred(D, key=OTHER)], ignore_policy=POLICY)
    assert subset.ignored_detections == 2
    assert (
        subset.ignored_ground_truth["car"] == subset.ignored_detections_would_match == 1
    )


def test_T90_missing_or_invalid_policy_and_options():
    data = Dataset(frozenset([K]), (gt(),), {"S1": (REGION,)})
    with pytest.raises(UnresolvedIgnorePolicyError):
        evaluate(data, [pred()], ignore_policy=None)
    with pytest.raises(ValueError, match="IgnorePolicy"):
        evaluate(data, [pred()], ignore_policy="unknown")
    for value in (-0.1, 1.1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="threshold"):
            single([], [], threshold=value)
    for options in ({"inclusive": "False"}, {"apply_to_gt": 0}):
        with pytest.raises(ValueError, match="booleans"):
            single([], [], **options)


def test_T91_union_against_independent_cell_counts():
    # Integral boundaries make unit cell enumeration an exact independent oracle.
    regions = (A, C, D, Box(2, 3, 9, 20), Box(1, 15, 19, 17))
    for size in range(len(regions) + 1):
        for subset in combinations(regions, size):
            cells = {
                (x, y)
                for b in subset
                for x in range(b.x1, b.x2)
                for y in range(b.y1, b.y2)
            }
            assert union_fraction(REGION, subset) == Fraction(len(cells), 400)


def test_T92_removed_gt_cannot_match_a_surviving_detection():
    result = single([gt(D)], [pred(A)], (STRIP,))
    assert result.ignored_ground_truth["car"] == 1
    assert result.ignored_detections == 0
    assert result.classes["car"].operating == OperatingPoint(0, 1, 0, 0, None)


def test_T93_decimal_threshold_equality():
    # Compare the exact area ratio 40/100 with the configured decimal 0.4.
    inclusive = single([gt()], [pred()], (STRIP,), threshold=0.4)
    strict = single([gt()], [pred()], (STRIP,), threshold=0.4, inclusive=False)
    assert inclusive.ignored_ground_truth["car"] == inclusive.ignored_detections == 1
    assert strict.ignored_ground_truth["car"] == strict.ignored_detections == 0
