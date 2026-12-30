"""Pilot and full collection. The only dataset inputs are frozen paths and their images."""

import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any

from .metadata import MAX_DET, RunLog, digest, identity, line, sealed, settings
from .paths import SEQUENCES, Frame, external, read_inputs
from .storage import (
    DEGENERATE_REASONS,
    DegenerateTracker,
    Prediction,
    publish,
    verify_sequence,
)


@dataclass
class Worker:
    """Injected services keep all model dependencies out of the collection logic."""

    decode: Callable[[Path], Any]
    detector: Any
    environment: dict
    conditions: dict
    inspect: Callable[[], dict]
    verify_weights: Callable[[], None]
    resources: Callable[[], dict]
    startup_s: float = 0.0
    warnings: list[str] = field(default_factory=list)


def groups(frames):
    return {
        seq: tuple(items) for seq, items in groupby(frames, key=lambda f: f.sequence)
    }


def _check_space(parent: Path, frames: tuple[Frame, ...]):
    # Budget worst-case JSONL across valid, degenerate and ledger files, even on an empty pilot.
    large = sys.float_info.max
    label = max(("car", "motorcycle", "bus", "truck"), key=len)
    wide = Prediction(label, 0.1, -large, -large, large, large).record(frames[-1])
    wide["confidence"] = large
    wide_degenerate = dict(
        sequence=frames[-1].sequence,
        frame_num=frames[-1].frame_num,
        position=MAX_DET,
        label=label,
        coco_id=7,
        confidence=large,
        x1=-large,
        y1=-large,
        x2=-large,
        y2=-large,
        reason=max(DEGENERATE_REASONS, key=len),
    )
    ledger = dict(
        sequence=frames[0].sequence,
        frame_num=frames[-1].frame_num,
        success=True,
        count=MAX_DET,
        offset=len(frames) * MAX_DET,
        degenerate_count=MAX_DET,
        degenerate_offset=len(frames) * MAX_DET,
    )
    per_detection = max(len(line(wide)), len(line(wide_degenerate)))
    needed = len(frames) * (MAX_DET * per_detection + len(line(ledger)))
    if shutil.disk_usage(parent).free < needed:
        raise OSError("insufficient disk space for next sequence at detection cap")


def _predict(m1, frames, worker, log):
    for frame in frames:
        image = worker.decode(frame.local(m1))
        boxes = worker.detector.detect(image)
        log.observe()
        yield frame, boxes


def _check_contents(directory, sequences, *, complete):
    files = {"metadata.json", *sequences}
    if complete:
        files.add("seal.json")
    if {p.name for p in directory.iterdir()} != files:
        raise ValueError("missing or extra sequence or output")


def verify_collection(run: Path, purpose: str):
    if purpose not in ("pilot", "full"):
        raise ValueError("not a prediction run")
    run = external(run)
    directory = run / purpose
    lists, hashes = read_inputs(run, purpose)
    frames = lists["sample" if purpose == "pilot" else "full"]
    data = sealed(directory)
    config = data["config"]
    if (
        config["purpose"] != purpose
        or config["run_id"] != run.name
        or config["inputs_sha256"] != hashes
        or config["requested"] != settings(purpose)
    ):
        raise ValueError("prediction run identity mismatch")
    sequences = groups(frames)
    _check_contents(directory, sequences, complete=True)
    if set(data["sequences"]) != set(sequences):
        raise ValueError("incorrect sequence set")
    tracker = DegenerateTracker()
    for name, subset in sequences.items():
        saved = data["sequences"][name]
        if saved["marker_sha256"] != digest(directory / name / "complete.json"):
            raise ValueError("sequence marker hash mismatch")
        marker = verify_sequence(directory / name, subset, data["config_sha256"])
        if saved["marker"] != marker:
            raise ValueError("sequence metadata mismatch")
        tracker.add_published(name, marker)
    if data.get("degenerate") != tracker.snapshot():
        raise ValueError("run degenerate summary mismatch")
    return data, sequences


def project_cost(data: dict) -> dict:
    """Extrapolate measured per-sequence I/O, detection and serialization only."""
    if data["config"]["purpose"] != "pilot" or data["status"] != "complete":
        raise ValueError("requires a completed pilot")
    seconds = data["attempts"][0]["startup_s"]
    size = 0
    for name, (_, length) in SEQUENCES.items():
        summary = data["sequences"][name]
        marker = summary["marker"]
        factor = length / marker["counts"]["frames"]
        if summary["finalization_s"] is None:
            raise ValueError("interrupted pilot: missing finalization measurement")
        seconds += factor * marker["processing_s"] + summary["finalization_s"]
        size += factor * marker["bytes"]
    return {"projected_full_collection_s": seconds, "projected_full_jsonl_bytes": size}


def collect(m1: Path, run: Path, purpose: str, worker: Worker) -> dict:
    """One explicitly selected phase per invocation. Never chain a pilot into a full run."""
    if purpose not in ("pilot", "full"):
        raise ValueError("choose pilot or full")
    run = external(run)
    directory = run / purpose
    lists, hashes = read_inputs(run, purpose)
    config = identity(run, purpose, hashes, worker.environment)
    worker.verify_weights()
    if (directory / "seal.json").exists():
        data, _ = verify_collection(run, purpose)
        if data["config"] != config:
            raise ValueError("resume configuration mismatch")
        return data
    sequences = groups(lists["sample" if purpose == "pilot" else "full"])
    with RunLog(directory, config, worker) as log:
        tracker = DegenerateTracker()
        log.set_tracker(tracker)
        saved = log.data["sequences"]
        for name, frames in sequences.items():
            target = directory / name
            existing = target.exists()
            if name in saved and not existing:
                raise ValueError("published sequence missing")
            if not existing:
                _check_space(directory, frames)
            start = time.perf_counter()
            marker = publish(
                directory,
                frames,
                _predict(m1, frames, worker, log),
                log.id,
                on_detection=None if existing else tracker.observe,
                on_partial_discarded=log.sync_degenerate,
            )
            elapsed = time.perf_counter() - start
            marker_hash = digest(target / "complete.json")
            if name in saved:
                if (
                    saved[name]["marker_sha256"] != marker_hash
                    or saved[name]["marker"] != marker
                ):
                    raise ValueError("published sequence changed")
                if existing:
                    tracker.add_published(name, marker)
                log.sync_degenerate()
            else:
                if existing:
                    tracker.add_published(name, marker)
                saved[name] = {
                    "marker": marker,
                    "marker_sha256": marker_hash,
                    "finalization_s": (
                        None if existing else elapsed - marker["processing_s"]
                    ),
                }
                log.sync_degenerate()
                log.checkpoint()
        _check_contents(directory, sequences, complete=False)
        log.finish()
    return log.data
