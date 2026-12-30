"""Ordered detection rows and a separate success ledger, published one sequence at a time."""

import json
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .metadata import CLASSES, MAX_DET, digest, line, load_json, save_json
from .paths import Frame, regular

FILES = ("frames.jsonl", "detections.jsonl", "degenerate.jsonl")
FRAME_WIDTH = 960.0
FRAME_HEIGHT = 540.0
LABEL_TO_CLASS = {label: cls_id for cls_id, label in CLASSES.items()}
DEGENERATE_REASONS = (
    "nonfinite_coordinates",
    "nonpositive_clipped_width",
    "nonpositive_clipped_height",
    "nonpositive_clipped_width_and_height",
)
CONFIDENCE_BANDS = ("<0.01", "[0.01,0.1)", "[0.1,0.4)", "[0.4,1]")
STOP_CONFIDENCE = 0.4
STOP_MIN_SAVED = 50_000
STOP_RATE_NUMERATOR = 1
STOP_RATE_DENOMINATOR = 100
_NONFINITE_TOKENS = {
    "inf": math.inf,
    "-inf": -math.inf,
    "nan": math.nan,
    "-nan": math.copysign(math.nan, -1.0),
}
_VALID_KEYS = {"sequence", "frame_num", "label", "confidence", "x1", "y1", "x2", "y2"}
_DEGENERATE_KEYS = {
    "sequence",
    "frame_num",
    "position",
    "label",
    "coco_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "reason",
}


def encode_coord(value: float) -> float | dict[str, str]:
    """Encode non-finite floats reversibly in strict JSON; leave finite floats untouched."""
    if type(value) is not float:
        raise ValueError("coordinate must be a float")
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return {"nonfinite": "-nan" if math.copysign(1.0, value) < 0 else "nan"}
    return {"nonfinite": "inf" if value > 0 else "-inf"}


def decode_coord(value) -> float:
    """Decode finite floats or explicit non-finite coordinate tokens."""
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("raw nonfinite JSON float is forbidden")
        return value
    if (
        isinstance(value, dict)
        and set(value.keys()) == {"nonfinite"}
        and isinstance(value["nonfinite"], str)
        and value["nonfinite"] in _NONFINITE_TOKENS
    ):
        return _NONFINITE_TOKENS[value["nonfinite"]]
    raise ValueError("invalid coordinate encoding")


def classify_degeneracy(x1: float, y1: float, x2: float, y2: float) -> str | None:
    """Return rejection reason for non-finite or non-positive clipped boxes, else None."""
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return "nonfinite_coordinates"
    bad_w = max(0.0, x1) >= min(FRAME_WIDTH, x2)
    bad_h = max(0.0, y1) >= min(FRAME_HEIGHT, y2)
    if bad_w and bad_h:
        return "nonpositive_clipped_width_and_height"
    if bad_w:
        return "nonpositive_clipped_width"
    if bad_h:
        return "nonpositive_clipped_height"
    return None


def confidence_band(confidence: float) -> str:
    if confidence < 0.01:
        return "<0.01"
    if confidence < 0.1:
        return "[0.01,0.1)"
    if confidence < 0.4:
        return "[0.1,0.4)"
    return "[0.4,1]"


def empty_degenerate_counts() -> dict:
    return {
        "count": 0,
        "by_label": {label: 0 for label in CLASSES.values()},
        "by_confidence_band": {band: 0 for band in CONFIDENCE_BANDS},
    }


def finalize_degenerate_summary(valid: int, counts: dict) -> dict:
    total = valid + counts["count"]
    return {
        "count": counts["count"],
        "by_label": dict(counts["by_label"]),
        "by_confidence_band": dict(counts["by_confidence_band"]),
        "rate": counts["count"] / total if total else None,
    }


class DegenerateStopError(RuntimeError):
    def __init__(self, reason: str, message: str, summary: dict):
        super().__init__(message)
        self.reason = reason
        self.summary = summary


@dataclass(frozen=True, slots=True)
class Prediction:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self):
        values = (self.confidence, self.x1, self.y1, self.x2, self.y2)
        if not all(type(x) is float and math.isfinite(x) for x in values):
            raise ValueError("confidence and coordinates must be finite floats")
        if self.label not in CLASSES.values() or not 0 <= self.confidence <= 1:
            raise ValueError("invalid label or confidence")
        # Positive extent after intersection also implies positive original extent.
        if max(0, self.x1) >= min(960, self.x2) or max(0, self.y1) >= min(540, self.y2):
            raise ValueError("nonpositive box area before or after clipping")

    def record(self, frame: Frame) -> dict:
        return dict(
            sequence=frame.sequence,
            frame_num=frame.frame_num,
            label=self.label,
            confidence=self.confidence,
            x1=self.x1,
            y1=self.y1,
            x2=self.x2,
            y2=self.y2,
        )


@dataclass(frozen=True, slots=True)
class DegenerateDetection:
    label: str
    coco_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    reason: str

    def __post_init__(self):
        if (
            type(self.confidence) is not float
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("confidence must be a finite float in [0, 1]")
        if any(type(v) is not float for v in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("coordinates must be floats")
        if (
            self.label not in LABEL_TO_CLASS
            or type(self.coco_id) is not int
            or self.coco_id != LABEL_TO_CLASS[self.label]
        ):
            raise ValueError("invalid label or COCO class ID")
        expected = classify_degeneracy(self.x1, self.y1, self.x2, self.y2)
        if (
            expected is None
            or self.reason not in DEGENERATE_REASONS
            or self.reason != expected
        ):
            raise ValueError("invalid degenerate box or rejection reason")

    def record(self, frame: Frame, position: int) -> dict:
        if type(position) is not int or not 1 <= position <= MAX_DET:
            raise ValueError("invalid degenerate return position")
        return dict(
            sequence=frame.sequence,
            frame_num=frame.frame_num,
            position=position,
            label=self.label,
            coco_id=self.coco_id,
            confidence=self.confidence,
            x1=encode_coord(self.x1),
            y1=encode_coord(self.y1),
            x2=encode_coord(self.x2),
            y2=encode_coord(self.y2),
            reason=self.reason,
        )


class DegenerateTracker:
    """Exact per-detection degenerate counters and stop-threshold checks."""

    def __init__(self):
        self.valid = 0
        self.count = 0
        self.by_label = {label: 0 for label in CLASSES.values()}
        self.by_confidence_band = {band: 0 for band in CONFIDENCE_BANDS}
        self.stop_reason = None

    def snapshot(self) -> dict:
        total = self.valid + self.count
        return {
            "valid": self.valid,
            "count": self.count,
            "total_saved": total,
            "by_label": dict(self.by_label),
            "by_confidence_band": dict(self.by_confidence_band),
            "rate": self.count / total if total else None,
            "rate_by_label": {
                label: self.by_label[label] / total if total else None
                for label in CLASSES.values()
            },
            "rate_by_confidence_band": {
                band: self.by_confidence_band[band] / total if total else None
                for band in CONFIDENCE_BANDS
            },
            "stop_reason": self.stop_reason,
        }

    def _check_rate(self, location: str) -> None:
        total = self.valid + self.count
        if (
            total >= STOP_MIN_SAVED
            and self.count * STOP_RATE_DENOMINATOR > total * STOP_RATE_NUMERATOR
        ):
            self.stop_reason = "degenerate_rate_gt_0.01"
            raise DegenerateStopError(
                self.stop_reason,
                f"degenerate fraction {self.count}/{total} exceeds 1% at {location}",
                self.snapshot(),
            )

    def observe(
        self, frame: Frame, position: int, box: Prediction | DegenerateDetection
    ) -> None:
        if isinstance(box, Prediction):
            self.valid += 1
        elif isinstance(box, DegenerateDetection):
            self.count += 1
            self.by_label[box.label] += 1
            self.by_confidence_band[confidence_band(box.confidence)] += 1
            if box.confidence >= STOP_CONFIDENCE:
                self.stop_reason = "degenerate_confidence_gte_0.4"
                raise DegenerateStopError(
                    self.stop_reason,
                    f"degenerate detection confidence {box.confidence} >= 0.4 "
                    f"({box.label}, {box.reason}) at {frame.key} position {position}",
                    self.snapshot(),
                )
        else:
            raise ValueError("unexpected detection type")
        self._check_rate(f"{frame.key} position {position}")

    def add_published(self, sequence: str, marker: dict) -> None:
        degenerate = marker["degenerate"]
        self.valid += marker["counts"]["detections"]
        self.count += degenerate["count"]
        for label in CLASSES.values():
            self.by_label[label] += degenerate["by_label"][label]
        for band in CONFIDENCE_BANDS:
            self.by_confidence_band[band] += degenerate["by_confidence_band"][band]
        if degenerate["by_confidence_band"]["[0.4,1]"] > 0:
            self.stop_reason = "degenerate_confidence_gte_0.4"
            raise DegenerateStopError(
                self.stop_reason,
                f"published sequence {sequence} contains degenerate detection confidence >= 0.4",
                self.snapshot(),
            )
        self._check_rate(f"published sequence {sequence}")


def _ledger(
    frame: Frame, count: int, offset: int, degenerate_count: int, degenerate_offset: int
) -> dict:
    return dict(
        sequence=frame.sequence,
        frame_num=frame.frame_num,
        success=True,
        count=count,
        offset=offset,
        degenerate_count=degenerate_count,
        degenerate_offset=degenerate_offset,
    )


def _row(stream) -> dict:
    raw = stream.readline()
    if not raw:
        raise ValueError("missing JSONL row")
    item = json.loads(raw)
    if not isinstance(item, dict) or line(item) != raw:
        raise ValueError("noncanonical JSONL row")
    return item


def sequence_rows(
    directory: Path, frames: Sequence[Frame]
) -> Iterator[tuple[Frame, list[Prediction], list[tuple[int, DegenerateDetection]]]]:
    """Validate ledger, valid and degenerate files even if hashes were recomputed."""
    with (
        regular(directory / FILES[0]).open("rb") as ledger,
        regular(directory / FILES[1]).open("rb") as detections,
        regular(directory / FILES[2]).open("rb") as degenerates,
    ):
        offset = degenerate_offset = 0
        for frame in frames:
            entry = _row(ledger)
            count = entry.get("count")
            degenerate_count = entry.get("degenerate_count")
            if (
                type(count) is not int
                or type(degenerate_count) is not int
                or count < 0
                or degenerate_count < 0
                or count + degenerate_count > MAX_DET
            ):
                raise ValueError("invalid frame count")
            if line(entry) != line(
                _ledger(frame, count, offset, degenerate_count, degenerate_offset)
            ):
                raise ValueError(f"unexpected frame key, offset or status: {frame.key}")
            boxes = []
            for _ in range(count):
                item = _row(detections)
                if item.keys() != _VALID_KEYS:
                    raise ValueError("invalid detection schema")
                if Frame(item.pop("sequence"), item.pop("frame_num")) != frame:
                    raise ValueError("detection key mismatch")
                boxes.append(Prediction(**item))
            rejected = []
            total_in_frame = count + degenerate_count
            prev_position = 0
            for _ in range(degenerate_count):
                item = _row(degenerates)
                if item.keys() != _DEGENERATE_KEYS:
                    raise ValueError("invalid degenerate detection schema")
                if Frame(item.pop("sequence"), item.pop("frame_num")) != frame:
                    raise ValueError("degenerate detection key mismatch")
                position = item.pop("position")
                if (
                    type(position) is not int
                    or not prev_position < position <= total_in_frame
                ):
                    raise ValueError("invalid degenerate return position")
                prev_position = position
                for coord in ("x1", "y1", "x2", "y2"):
                    item[coord] = decode_coord(item[coord])
                rejected.append((position, DegenerateDetection(**item)))
            yield frame, boxes, rejected
            offset += count
            degenerate_offset += degenerate_count
        if ledger.read(1) or detections.read(1) or degenerates.read(1):
            raise ValueError("extra frame or detection")


def rows(
    directory: Path, frames: Sequence[Frame]
) -> Iterator[tuple[Frame, list[Prediction]]]:
    """Validate all sequence files and yield valid predictions only for scoring."""
    for frame, boxes, _ in sequence_rows(directory, frames):
        yield frame, boxes


def _counts(frames, total, capped):
    return {"frames": len(frames), "detections": total, "frames_at_cap": capped}


def verify_sequence(directory: Path, frames: Sequence[Frame], config_id: str) -> dict:
    if directory.resolve() != directory or {p.name for p in directory.iterdir()} != {
        *FILES,
        "complete.json",
    }:
        raise ValueError("unexpected sequence directory contents")
    marker = load_json(directory / "complete.json")
    if marker["config_sha256"] != config_id:
        raise ValueError("sequence configuration mismatch")
    if marker["sha256"] != {name: digest(directory / name) for name in FILES}:
        raise ValueError("sequence file hash mismatch")
    if marker["bytes"] != sum((directory / name).stat().st_size for name in FILES):
        raise ValueError("sequence size mismatch")
    total = capped = 0
    degenerate_counts = empty_degenerate_counts()
    for _, boxes, rejected in sequence_rows(directory, frames):
        total += len(boxes)
        degenerate_counts["count"] += len(rejected)
        for _, box in rejected:
            degenerate_counts["by_label"][box.label] += 1
            degenerate_counts["by_confidence_band"][
                confidence_band(box.confidence)
            ] += 1
        capped += len(boxes) + len(rejected) == MAX_DET
    if marker["counts"] != _counts(frames, total, capped):
        raise ValueError("sequence count mismatch")
    if marker.get("degenerate") != finalize_degenerate_summary(
        total, degenerate_counts
    ):
        raise ValueError("sequence degenerate summary mismatch")
    return marker


def publish(
    parent: Path,
    frames: Sequence[Frame],
    results: Iterable[tuple[Frame, Sequence[Prediction | DegenerateDetection]]],
    config_id: str,
    *,
    on_detection: (
        Callable[[Frame, int, Prediction | DegenerateDetection], None] | None
    ) = None,
    on_partial_discarded: Callable[[], None] | None = None,
) -> dict:
    """Consume the lazy results only for unpublished sequences. Never append."""
    if (
        not frames
        or list(frames) != sorted(set(frames))
        or frames[0].sequence != frames[-1].sequence
    ):
        raise ValueError("expected a single ordered sequence of unique keys")
    seq = frames[0].sequence
    final = parent / seq
    if final.exists():
        return verify_sequence(final, frames, config_id)
    partial = parent / f".{seq}.partial"
    if partial.exists():
        if partial.resolve() != partial or not partial.is_dir():
            raise ValueError("redirected partial directory")
        leftovers = list(partial.iterdir())
        if any(
            p.name not in {*FILES, "complete.json", ".complete.json.pending"}
            for p in leftovers
        ):
            raise ValueError("unexpected file in partial sequence")
        nonempty_streams = []
        other_files = []
        for path in leftovers:
            regular(path)
            if path.name in FILES[1:] and path.stat().st_size > 0:
                nonempty_streams.append(path)
            else:
                other_files.append(path)
        for path in other_files:
            regular(path).unlink()
        # Losing the first populated stream invalidates the prior summary.
        if nonempty_streams:
            regular(nonempty_streams[0]).unlink()
        if on_partial_discarded is not None:
            on_partial_discarded()
        for path in nonempty_streams[1:]:
            regular(path).unlink()
    else:
        partial.mkdir()
    offset = degenerate_offset = capped = 0
    degenerate_counts = empty_degenerate_counts()
    expected_hashes = {name: sha256() for name in FILES}
    start = time.perf_counter()
    with (
        (partial / FILES[0]).open("xb") as ledger,
        (partial / FILES[1]).open("xb") as predictions,
        (partial / FILES[2]).open("xb") as degenerates,
    ):

        def emit(stream, name: str, payload: dict) -> None:
            encoded = line(payload)
            stream.write(encoded)
            expected_hashes[name].update(encoded)

        for expected, (frame, boxes) in zip(frames, results, strict=True):
            if frame != expected or len(boxes) > MAX_DET:
                raise ValueError(
                    f"unexpected frame key or detection count: {frame.key}"
                )
            valid_count = degenerate_count = 0
            for position, box in enumerate(boxes, 1):
                if isinstance(box, Prediction):
                    emit(predictions, FILES[1], box.record(frame))
                    valid_count += 1
                elif isinstance(box, DegenerateDetection):
                    emit(degenerates, FILES[2], box.record(frame, position))
                    degenerate_count += 1
                    degenerate_counts["count"] += 1
                    degenerate_counts["by_label"][box.label] += 1
                    degenerate_counts["by_confidence_band"][
                        confidence_band(box.confidence)
                    ] += 1
                else:
                    raise ValueError("unexpected detection type")
                if on_detection is not None:
                    on_detection(frame, position, box)
            emit(
                ledger,
                FILES[0],
                _ledger(
                    frame, valid_count, offset, degenerate_count, degenerate_offset
                ),
            )
            offset += valid_count
            degenerate_offset += degenerate_count
            capped += len(boxes) == MAX_DET
        for stream in (ledger, predictions, degenerates):
            stream.flush()
            os.fsync(stream.fileno())
    elapsed = time.perf_counter() - start
    actual_hashes = {name: digest(partial / name) for name in FILES}
    if actual_hashes != {name: h.hexdigest() for name, h in expected_hashes.items()}:
        raise ValueError("staged sequence files differ from intended stream")
    marker = {
        "config_sha256": config_id,
        "counts": _counts(frames, offset, capped),
        "degenerate": finalize_degenerate_summary(offset, degenerate_counts),
        "processing_s": elapsed,
        "collection_frames_per_s": len(frames) / elapsed if elapsed else None,
        "bytes": sum((partial / name).stat().st_size for name in FILES),
        "sha256": actual_hashes,
    }
    save_json(partial / "complete.json", marker)
    verify_sequence(partial, frames, config_id)
    partial.rename(final)
    return marker
