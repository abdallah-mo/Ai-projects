"""Continuous XYXY coordinates; no inclusive-pixel adjustment."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Iterable

WIDTH, HEIGHT = 960, 540


@dataclass(frozen=True, slots=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self):
        if not all(map(isfinite, (self.x1, self.y1, self.x2, self.y2))):
            raise ValueError("non-finite box coordinate")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("box must have positive width and height")

    @classmethod
    def from_xywh(cls, left: float, top: float, width: float, height: float) -> "Box":
        return cls(left, top, left + width, top + height)

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def clipped(self) -> "Box":
        """Intersect with the frame. Reject boxes entirely outside it."""
        if 0 <= self.x1 and self.x2 <= WIDTH and 0 <= self.y1 and self.y2 <= HEIGHT:
            return self
        left, top = max(0, self.x1), max(0, self.y1)
        right, bottom = min(WIDTH, self.x2), min(HEIGHT, self.y2)
        if left >= right or top >= bottom:
            raise ValueError("zero area after clipping")
        return Box(left, top, right, bottom)


def intersection(a: Box, b: Box) -> float:
    w = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    h = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return w * h


def iou(a: Box, b: Box) -> float:
    shared = intersection(a, b)
    return shared / (a.area + b.area - shared)


def detection_overlap(detection: Box, region: Box) -> float:
    """Geometric fraction only. This function makes no exclusion decision."""
    return intersection(detection, region) / detection.area


def union_fraction(box: Box, regions: Iterable[Box]) -> Fraction:
    """Fraction of a clipped box covered by the union of clipped rectangles.

    Within each vertical strip the active y intervals are constant. Merge them
    before multiplying by strip width, so overlapping regions count only once.
    Fractions preserve the supplied coordinates exactly through the comparison.
    """
    rectangles = []
    edges = set()
    for region in regions:
        left, right = max(box.x1, region.x1), min(box.x2, region.x2)
        top, bottom = max(box.y1, region.y1), min(box.y2, region.y2)
        if left < right and top < bottom:
            rectangles.append((left, right, top, bottom))
            edges.update((left, right))
    if not rectangles:
        return Fraction(0)

    xs = sorted(edges)
    area = Fraction(0)
    for x1, x2 in zip(xs, xs[1:]):
        intervals = sorted(
            (top, bottom)
            for left, right, top, bottom in rectangles
            if left <= x1 < right
        )
        end = box.y1
        height = Fraction(0)
        for top, bottom in intervals:
            if bottom > end:
                height += Fraction(bottom) - Fraction(max(top, end))
                end = bottom
        area += (Fraction(x2) - Fraction(x1)) * height
    width = Fraction(box.x2) - Fraction(box.x1)
    height = Fraction(box.y2) - Fraction(box.y1)
    return area / (width * height)
