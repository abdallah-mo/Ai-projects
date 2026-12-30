import pytest

from ..evaluator import evaluate
from ..geometry import Box, detection_overlap, intersection, iou
from ..matching import IgnorePolicy, UnresolvedIgnorePolicyError
from ..models import Dataset
from .examples import OTHER, REGION, A, K, gt, pred


def test_T15_xywh_conversion():
    assert Box.from_xywh(100, 50, 80, 40) == Box(100, 50, 180, 90)


def test_T16_right_bottom_clipping():
    box = Box(950, 530, 961, 540.5)
    assert box.area == 115.5
    assert box.clipped() == Box(950, 530, 960, 540)
    assert box.clipped().area == 100


def test_T17_left_top_clipping():
    assert Box(-2, -1, 10, 10).clipped() == A


def test_T18_in_bounds():
    assert A.clipped() == A
    assert Dataset(frozenset([K]), (gt(),)).clipped_target_count == 0


def test_T19_zero_original_area():
    with pytest.raises(ValueError, match="positive"):
        Box(5, 5, 5, 10)


def test_T20_zero_clipped_area():
    with pytest.raises(ValueError, match="zero area after clipping"):
        pred(Box(960, 10, 965, 20))


def test_T21_original_retained():
    raw = Box(950, 530, 961, 541)
    target = gt(raw)
    assert target.box == Box(950, 530, 960, 540)
    assert target.original == raw == Box(950, 530, 961, 541)


def test_T22_touching():
    assert iou(A, Box(10, 0, 20, 10)) == 0


def test_T23_nonfinite():
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="non-finite"):
            Box(0, 0, value, 10)


def test_T24_inside_geometry_only():
    assert intersection(A, REGION) == 100
    assert iou(A, REGION) == 0.25
    assert detection_overlap(A, REGION) == 1


def test_T25_partial_geometry_only():
    box = Box(15, 0, 25, 10)
    assert intersection(box, REGION) == 50
    assert iou(box, REGION) == pytest.approx(1 / 9)
    assert detection_overlap(box, REGION) == 0.5


def test_T26_outside_geometry_only():
    box = Box(30, 0, 40, 10)
    assert iou(box, REGION) == detection_overlap(box, REGION) == 0


def test_T27_no_assumed_precedence():
    data = Dataset(frozenset([K]), (gt(),), {"S1": (REGION,)})
    assert iou(pred().box, data.targets[0].box) == 1
    assert detection_overlap(pred().box, REGION) == 1
    with pytest.raises(UnresolvedIgnorePolicyError):
        evaluate(data, [pred()])


def test_T28_region_sequence_isolation():
    data = Dataset(frozenset([K, OTHER]), (), {"S1": (REGION,)})
    result = evaluate(data, [pred(key=OTHER)], frame_keys=[OTHER])
    assert result.classes["car"].operating.fp == 1
    assert result.ignored_detections == 0


def test_T29_unresolved_policy_blocks_even_with_no_predictions():
    data = Dataset(frozenset([K]), (), {"S1": (REGION,)})
    with pytest.raises(
        UnresolvedIgnorePolicyError, match="no exclusion policy approved"
    ):
        evaluate(data, [])
    with pytest.raises(UnresolvedIgnorePolicyError):
        evaluate(data, [pred()], ignore_policy=IgnorePolicy.UNRESOLVED)
