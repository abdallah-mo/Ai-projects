"""Input records retain their original coordinates alongside evaluation copies."""

from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from .geometry import Box

FrameKey = tuple[str, int]
MAIN = ("car", "bus")
DIAGNOSTIC = ("van", "others")
XML_CLASSES = MAIN + DIAGNOSTIC
PREDICTIONS = MAIN + ("truck", "motorcycle")


@dataclass(frozen=True, slots=True)
class GroundTruth:
    frame: FrameKey
    target_id: int
    label: str
    original: Box
    box: Box = field(init=False)

    def __post_init__(self):
        if self.label not in XML_CLASSES:
            raise ValueError(f"unsupported XML class: {self.label}")
        object.__setattr__(self, "box", self.original.clipped())


@dataclass(frozen=True, slots=True)
class Detection:
    frame: FrameKey
    label: str
    confidence: float
    original: Box
    box: Box = field(init=False)

    def __post_init__(self):
        if self.label not in PREDICTIONS:
            raise ValueError(f"unsupported prediction: {self.label}")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError(f"{self.frame}: invalid confidence {self.confidence}")
        object.__setattr__(self, "box", self.original.clipped())


@dataclass(frozen=True, slots=True)
class Dataset:
    frames: frozenset[FrameKey]
    targets: tuple[GroundTruth, ...]
    regions: Mapping[str, tuple[Box, ...]] = field(default_factory=dict)
    image_paths: Mapping[FrameKey, str] = field(default_factory=dict)
    clipped_regions: Mapping[str, tuple[Box, ...]] = field(init=False)

    def __post_init__(self):
        keys = frozenset(self.frames)
        if any(not s or not isinstance(n, int) or n < 1 for s, n in keys):
            raise ValueError("invalid frame key")
        if self.image_paths and self.image_paths.keys() != keys:
            raise ValueError("image paths do not match frame keys")
        targets = tuple(self.targets)
        seen = set()
        for target in targets:
            identity = (target.frame, target.target_id)
            if target.frame not in keys:
                raise ValueError(f"unknown target frame: {target.frame}")
            if identity in seen:
                raise ValueError(f"duplicate target ID: {identity}")
            seen.add(identity)
        regions = {s: tuple(boxes) for s, boxes in self.regions.items()}
        if regions.keys() - {s for s, _ in keys}:
            raise ValueError("region for unknown sequence")
        clipped = {s: tuple(b.clipped() for b in boxes) for s, boxes in regions.items()}
        object.__setattr__(self, "frames", keys)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(
            self, "image_paths", MappingProxyType(dict(self.image_paths))
        )
        object.__setattr__(self, "regions", MappingProxyType(regions))
        object.__setattr__(self, "clipped_regions", MappingProxyType(clipped))

    @property
    def clipped_target_count(self) -> int:
        return sum(t.original != t.box for t in self.targets)

    @property
    def clipped_region_count(self) -> int:
        return sum(
            raw != clipped
            for sequence, boxes in self.regions.items()
            for raw, clipped in zip(boxes, self.clipped_regions[sequence])
        )

    def subset(self, keys: frozenset[FrameKey]) -> "Dataset":
        if keys - self.frames:
            raise ValueError(f"unknown subset keys: {keys - self.frames}")
        sequences = {s for s, _ in keys}
        return Dataset(
            keys,
            tuple(t for t in self.targets if t.frame in keys),
            {s: boxes for s, boxes in self.regions.items() if s in sequences},
            {k: self.image_paths[k] for k in keys} if self.image_paths else {},
        )
