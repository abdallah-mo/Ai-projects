import pytest

from ..metrics import OperatingPoint
from .examples import K2, A, B, C, E, K, gt, pred, score


def test_T30_ranking_changes_ap():
    high_tp = score([gt()], [pred(B, 0.8), pred(A, 0.9)])
    high_fp = score([gt()], [pred(A, 0.8), pred(B, 0.9)])
    assert high_tp.classes["car"].ap50 == 1
    assert high_fp.classes["car"].ap50 == 0.5


def test_T31_perfect():
    result = score([gt(), gt(B, "bus", 2)], [pred(), pred(B, label="bus")])
    for label in ("car", "bus"):
        assert list(result.classes[label].ap_by_iou.values()) == [1] * 10
    assert result.map50 == result.map50_95 == 1


def test_T32_no_detections():
    result = score([gt(), gt(B, "bus", 2)], [])
    for label in ("car", "bus"):
        assert result.classes[label].operating == OperatingPoint(0, 0, 1, None, 0)
        assert result.classes[label].ap50 == result.classes[label].ap50_95 == 0
    assert result.map50 == result.map50_95 == 0


def test_T33_partial_recall():
    result = score([gt(), gt(B, tid=2)], [pred()])
    assert result.classes["car"].ap50 == pytest.approx(51 / 101)


def test_T34_iou_sweep():
    result = score([gt()], [pred(E)]).classes["car"]
    assert tuple(result.ap_by_iou) == (
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
    )
    assert list(result.ap_by_iou.values()) == [1] * 6 + [0] * 4
    assert result.ap50 == 1
    assert result.ap50_95 == 0.6


def test_T35_equal_class_weights():
    result = score([gt(), gt(B, tid=2), gt(C, "bus", 3)], [pred(), pred(B)])
    assert result.classes["car"].support == 2
    assert result.classes["bus"].support == 1
    assert result.map50 == result.map50_95 == 0.5


def test_T36_operating_point_independent_of_envelope():
    # Ranked TP, FP, TP. At recall > 0.5 the envelope is 2/3.
    result = score([gt(), gt(B, tid=2)], [pred(), pred(C, 0.6), pred(B, 0.3)])
    car = result.classes["car"]
    assert car.operating == OperatingPoint(1, 1, 1, 0.5, 0.5)
    assert car.ap50 == pytest.approx(253 / 303)


def test_T37_confidence_boundary():
    car = score([gt()], [pred(score=0.4)]).classes["car"]
    assert car.operating == OperatingPoint(1, 0, 0, 1, 1)


def test_T38_below_operating_confidence():
    car = score([gt()], [pred(score=0.39)]).classes["car"]
    assert car.operating == OperatingPoint(0, 0, 1, None, 0)
    assert car.ap50 == 1


def test_T39_global_ranking():
    result = score([gt()], [pred(A, 0.8), pred(B, 0.9, key=K2)], (K, K2))
    assert result.classes["car"].ap50 == 0.5


def test_T40_absent_class():
    result = score([gt()], [pred()])
    assert result.classes["car"].ap50 == 1
    assert result.classes["bus"].ap50 is None
    assert result.map50 is result.map50_95 is None
    assert any("bus: no ground truth" in warning for warning in result.warnings)
