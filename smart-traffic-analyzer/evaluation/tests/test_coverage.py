from ..coverage import Coverage
from ..geometry import Box
from .examples import A, B, D, gt, pred, score


def test_T41_van_distribution():
    boxes = [Box(x, 0, x + 10, 10) for x in (0, 20, 40, 60)]
    targets = [gt(b, "van", i) for i, b in enumerate(boxes, 1)]
    result = score(targets, [pred(A), pred(B), pred(boxes[2], label="bus")])
    assert result.coverage["van"] == Coverage(2, 1, 0, 1)
    assert result.coverage["van"].fraction == 0.75


def test_T42_others_truck():
    result = score([gt(A, "others"), gt(B, "others", 2)], [pred(label="truck")])
    assert result.coverage["others"] == Coverage(0, 0, 1, 1)
    assert result.coverage["others"].fraction == 0.5
    assert set(result.classes) == {"car", "bus"}


def test_T43_motorcycle_excluded():
    result = score([gt(label="van")], [pred(label="motorcycle")])
    assert result.coverage["van"] == Coverage(0, 0, 0, 1)
    assert result.coverage["van"].fraction == 0


def test_T44_coverage_boundary():
    result = score([gt(label="van")], [pred(D, 0.4)])
    assert result.coverage["van"] == Coverage(1, 0, 0, 0)


def test_T45_coverage_tie_breakers():
    targets = [gt(label="van")]
    for detections in (
        [pred(D, 0.9), pred(A, 0.4, "bus")],
        [pred(A, 0.4), pred(A, 0.9, "bus")],
        [pred(A, 0.9, "bus"), pred(A, 0.9)],
    ):
        assert score(targets, detections).coverage["van"] == Coverage(0, 1, 0, 0)


def test_T46_no_remapping():
    result = score([gt(label="van")], [pred()])
    assert result.classes["car"].operating.fp == 1
    assert result.classes["car"].support == 0
    assert result.coverage["van"].fraction == 1


def test_T47_prediction_reuse():
    result = score([gt(A, "van"), gt(D, "van", 2)], [pred()])
    assert result.coverage["van"] == Coverage(2, 0, 0, 0)
    assert result.coverage["van"].fraction == 1


def test_T48_below_coverage_confidence():
    result = score([gt(label="van")], [pred(score=0.39)])
    assert result.coverage["van"].fraction == 0


def test_T73_unmatched_diagnostic_counter_does_not_change_metrics():
    main = [gt(A), gt(B, "bus", 2)]
    extra = [gt(A, "van", 3), gt(D, "others", 4)]
    detections = [
        pred(A),
        pred(B, label="bus"),  # TPs; A overlaps both diagnostics.
        pred(A, 0.8),  # Duplicate car FP; two overlaps, count once.
        pred(D, 0.4, "bus"),  # Bus FP at confidence boundary.
        pred(B, 0.7),  # Car FP away from both diagnostic boxes.
        pred(A, 0.39),
        pred(A, label="truck"),
        pred(A, label="motorcycle"),
    ]
    baseline = score(main, detections)
    result = score(main + extra, detections)
    assert baseline.unmatched_overlapping_van_or_others == 0
    assert result.unmatched_overlapping_van_or_others == 2
    assert result.classes["car"].operating.fp == 2
    assert result.classes["bus"].operating.fp == 1
    assert result.classes == baseline.classes
    assert result.map50 == result.map50_95 == 1
    # Exactly IoU 0.50 with a van alone must count.
    assert score([gt(label="van")], [pred(D)]).unmatched_overlapping_van_or_others == 1
