from ..matching import match_class
from ..metrics import OperatingPoint
from .examples import K2, OTHER, A, B, C, D, F, K, gt, pred, score


def test_T01_correct():
    result = score([gt()], [pred()]).classes["car"]
    assert result.operating == OperatingPoint(1, 0, 0, 1, 1)


def test_T02_duplicate():
    result = score([gt()], [pred(), pred(score=0.8)]).classes["car"]
    assert result.operating == OperatingPoint(1, 1, 0, 0.5, 1)
    assert result.ap50 == 1


def test_T03_wrong_class():
    result = score([gt()], [pred(label="bus")]).classes
    assert result["car"].operating == OperatingPoint(0, 0, 1, None, 0)
    assert result["car"].ap50 == 0
    assert result["bus"].operating == OperatingPoint(0, 1, 0, 0, None)


def test_T04_missed_target():
    result = score([gt(), gt(B, tid=2)], [pred()])
    assert result.classes["car"].operating == OperatingPoint(1, 0, 1, 1, 0.5)


def test_T05_empty_frame():
    assert score([], [pred()]).classes["car"].operating == OperatingPoint(
        0, 1, 0, 0, None
    )


def test_T06_exact_threshold():
    assert score([gt()], [pred(D)]).classes["car"].operating.tp == 1


def test_T07_below_threshold():
    assert score([gt()], [pred(F)]).classes["car"].operating == OperatingPoint(
        0, 1, 1, 0, 0
    )


def test_T08_partial_overlap():
    assert score([gt()], [pred(C)]).classes["car"].operating == OperatingPoint(
        0, 1, 1, 0, 0
    )


def test_T09_disjoint():
    assert score([gt()], [pred(B)]).classes["car"].operating == OperatingPoint(
        0, 1, 1, 0, 0
    )


def test_T10_different_frames():
    result = score([gt()], [pred(key=K2)], (K, K2))
    assert result.classes["car"].operating == OperatingPoint(0, 1, 1, 0, 0)


def test_T11_different_sequences():
    result = score([gt()], [pred(key=OTHER)], (K, OTHER))
    assert result.classes["car"].operating == OperatingPoint(0, 1, 1, 0, 0)


def test_T12_score_ties_preserve_input_order():
    assert score([gt()], [pred(B, 0.8), pred(A, 0.8)]).classes["car"].ap50 == 0.5
    assert score([gt()], [pred(A, 0.8), pred(B, 0.8)]).classes["car"].ap50 == 1


def test_T13_equal_iou_uses_smaller_id():
    matches = match_class([gt(tid=2), gt(tid=1)], [pred()], "car", 0.5)
    assert matches[0].target_id == 1


def test_T14_next_unmatched_target():
    targets = [gt(D, tid=1), gt(A, tid=2)]
    detections = [pred(), pred(score=0.8)]
    matches = match_class(targets, detections, "car", 0.5)
    assert [m.target_id for m in matches] == [2, 1]
    assert score(targets, detections).classes["car"].operating == OperatingPoint(
        2, 0, 0, 1, 1
    )
