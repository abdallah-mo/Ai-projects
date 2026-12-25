from collections import deque

import pytest

from src.utils import bottom_center, calculate_speed, is_crossing_line, smooth_speed


@pytest.mark.parametrize(
    "start,end,direction,expected",
    [
        (8, 10, "down", False),
        (10, 10, "both", False),
        (10, 11, "down", True),
        (11, 10, "up", True),
        (12, 8, "down", False),
        (8, 11, "both", True),
    ],
)
def test_line(start, end, direction, expected):
    assert is_crossing_line((3, start), (3, end), 10, direction) is expected


def test_first_observation():
    point = bottom_center([1, 0, 5, 7])
    assert point == (3, 7)
    assert not is_crossing_line(None, point, 5)
    assert calculate_speed(None, point, 30, 10) == 0


def test_calibration():
    assert calculate_speed((0, 0), (3, 4), 20, 10) == pytest.approx(36)
    assert calculate_speed((0, 0), (3, 4), 20, 20) == pytest.approx(18)


@pytest.mark.parametrize(
    "fps,scale", [(0, 10), (30, -1), (float("nan"), 10), (30, float("inf"))]
)
def test_invalid_calibration(fps, scale):
    with pytest.raises(ValueError):
        calculate_speed((0, 0), (1, 1), fps, scale)


def test_speed_window():
    values = deque([100, 20])
    assert smooth_speed(values, 10, 2) == 15
    with pytest.raises(ValueError):
        smooth_speed(values, 10, 0)
    assert list(values) == [20, 10]
