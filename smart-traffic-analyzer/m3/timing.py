"""Timing uses the wrapper only. No timed detections are persisted or scored."""

import math
import statistics
import time
from pathlib import Path

from .metadata import RunLog, digest, identity, line, save_json, sealed
from .paths import external, read_inputs, regular
from .workers import Worker

STAGES = ("preprocess", "inference", "postprocess")
REPEATS = (1, 2, 3)


def statistics_ms(values, *, fps=False):
    ordered = sorted(values)
    n = len(ordered)
    if not n or not all(math.isfinite(x) and x >= 0 for x in ordered):
        raise ValueError("expected finite nonnegative durations")
    median = statistics.median(ordered)
    result = {
        "n": n,
        "mean_ms": statistics.fmean(ordered),
        "median_ms": median,
        "p95_ms": ordered[(95 * n + 99) // 100 - 1],
    }
    if fps:
        result["fps"] = 1000 / median if median else None
    return result


def measure(m1, worker, warmup, sample, *, clock=time.perf_counter_ns, observe=None):
    for frame in warmup:
        worker.detector.detect(worker.decode(frame.local(m1)))
        if observe:
            observe()
    records = []
    for frame in sample:
        path = frame.local(m1)
        before = clock()
        image = worker.decode(path)
        decoded = clock()
        detections = worker.detector.detect(image)
        returned = clock()
        del detections
        if not before <= decoded <= returned:
            raise ValueError("non-monotonic timer")
        predictor = getattr(getattr(worker.detector, "model", None), "predictor", None)
        speed = getattr(predictor, "speed", None) or {}
        record = {
            "sequence": frame.sequence,
            "frame_num": frame.frame_num,
            "decode": (decoded - before) / 1e6,
            "detector": (returned - decoded) / 1e6,
            "end_to_end": (returned - before) / 1e6,
        }
        for name in STAGES:
            value = speed.get(name)
            record[name] = None if value is None else float(value)
            if value is None:
                worker.warnings.append(f"{frame.key}: missing predictor.speed.{name}")
        records.append(record)
        if observe:
            observe()
    return records


def summarize(records):
    result = {}
    for name in ("decode", "detector", "end_to_end", *STAGES):
        values = [row[name] for row in records if row[name] is not None]
        result[name] = (
            statistics_ms(values, fps=name in ("detector", "end_to_end"))
            if values
            else None
        )
    return result


def run_repeat(m1: Path, run: Path, worker: Worker, repeat: int) -> dict:
    """Invoke in a fresh process for each repeat. Interrupted repeats restart at warm-up."""
    if type(repeat) is not int or repeat not in REPEATS:
        raise ValueError("invalid repeat")
    run = external(run)
    lists, hashes = read_inputs(run, "timing")
    config = identity(run, "timing", hashes, worker.environment)
    directory = run / "timing" / str(repeat)
    worker.verify_weights()
    with RunLog(directory, config, worker) as log:
        records = measure(
            m1, worker, lists["warmup"], lists["sample"], observe=log.observe
        )
        path = directory / "milliseconds.jsonl"
        if path.exists():
            regular(path).unlink()
        with path.open("xb") as output:
            for record in records:
                output.write(line(record))
        log.data.update(
            repeat=repeat,
            summary=summarize(records),
            measurements_sha256=digest(path),
            warmup_frames=len(lists["warmup"]),
            timed_frames=len(records),
        )
        log.finish()
    return log.data


def combine(run: Path) -> dict:
    """Coordinator: compare all repeats without pooling or dropping slow frames."""
    run = external(run)
    directory = run / "timing"
    lists, hashes = read_inputs(run, "timing")
    repeats = []
    for i in REPEATS:
        data = sealed(directory / str(i))
        if (
            data["config"]["inputs_sha256"] != hashes
            or data["config"]["purpose"] != "timing"
            or data["config"]["run_id"] != run.name
            or data["warmup_frames"] != len(lists["warmup"])
            or data["timed_frames"] != len(lists["sample"])
        ):
            raise ValueError("incorrect timing input or frame count")
        if (
            data["repeat"] != i
            or digest(directory / str(i) / "milliseconds.jsonl")
            != data["measurements_sha256"]
        ):
            raise ValueError("incorrect repeat or measurement hash")
        if repeats and (data["config"], data["resolved"]) != (
            repeats[0]["config"],
            repeats[0]["resolved"],
        ):
            raise ValueError("timing configuration changed between repeats")
        repeats.append(data)
    summaries = [item["summary"] for item in repeats]
    ranges = {}
    for key in summaries[0]:
        if all(s[key] is not None for s in summaries):
            medians = [s[key]["median_ms"] for s in summaries]
            ranges[key] = [min(medians), max(medians)]
    result = {"repeats": summaries, "median_ranges_ms": ranges}
    save_json(directory / "summary.json", result)
    return result
