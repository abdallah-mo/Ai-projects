"""Offline regressions for the saved-row stop rules in M3 Design Addendum A."""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from m3.paths import SEQUENCES, encode, expected_frames
from m3.storage import (
    DegenerateDetection,
    DegenerateStopError,
    DegenerateTracker,
    Prediction,
    publish,
)
from m3.workers import collect

FIRST = "MVI_00001"
SECOND = "MVI_00002"
CAR = Prediction("car", 0.6, 10.0, 10.0, 20.0, 20.0)
BUS = Prediction("bus", 0.8, 10.0, 10.0, 20.0, 20.0)
BELOW_04 = 0.39999999999999997


def _collapsed(label, coco_id, confidence):
    return DegenerateDetection(
        label, coco_id, confidence, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
    )


LOW = _collapsed("truck", 7, 0.005)
MID = _collapsed("motorcycle", 3, 0.01)
EDGE = _collapsed("bus", 5, 0.1)
BELOW = _collapsed("bus", 5, BELOW_04)
AT_LIMIT = _collapsed("car", 2, 0.4)


def _full_inputs(tmp_path):
    m1, run = tmp_path / "m1", tmp_path / "synthetic"
    frames = expected_frames()
    (run / "inputs").mkdir(parents=True)
    (run / "inputs" / "full.txt").write_bytes(encode(frames))
    for frame in frames:
        path = m1 / frame.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{frame.sequence}:{frame.frame_num}", encoding="ascii")
    return m1, run


def _script(worker, results):
    seen = []

    def detect(token):
        seen.append(token)
        return results.get(token, ())

    worker.detector.detect = detect
    return seen


def _jsonl(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def _saved(directory):
    valid = [
        (r["sequence"], r["frame_num"], r["label"], r["confidence"])
        for r in _jsonl(directory / "detections.jsonl")
    ]
    rejected = [
        (
            r["sequence"],
            r["frame_num"],
            r["position"],
            r["label"],
            r["coco_id"],
            r["confidence"],
        )
        for r in _jsonl(directory / "degenerate.jsonl")
    ]
    return valid, rejected


def _first_ledger(count, degenerate_count):
    return {
        "sequence": SECOND,
        "frame_num": 1,
        "success": True,
        "count": count,
        "offset": 0,
        "degenerate_count": degenerate_count,
        "degenerate_offset": 0,
    }


def _interrupted(full, ledger):
    partial = full / f".{SECOND}.partial"
    metadata = json.loads((full / "metadata.json").read_bytes())
    assert metadata["status"] == "interrupted"
    assert set(metadata["sequences"]) == {FIRST}
    assert (full / FIRST / "complete.json").is_file()
    assert not (full / "seal.json").exists()
    assert not (full / SECOND).exists()
    assert not (partial / "complete.json").exists()
    assert _jsonl(partial / "frames.jsonl") == ledger
    return metadata, _saved(partial)


def _summary(valid, count, total, *, labels, bands, stop_reason=None):
    by_label = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, **labels}
    by_band = {"<0.01": 0, "[0.01,0.1)": 0, "[0.1,0.4)": 0, "[0.4,1]": 0, **bands}
    return {
        "valid": valid,
        "count": count,
        "total_saved": total,
        "stop_reason": stop_reason,
        "by_label": by_label,
        "by_confidence_band": by_band,
        "rate": count / total,
        "rate_by_label": {label: n / total for label, n in by_label.items()},
        "rate_by_confidence_band": {band: n / total for band, n in by_band.items()},
    }


def _assert_stop(metadata, error, expected):
    (attempt,) = metadata["attempts"]
    assert error.reason == attempt["stop_reason"] == expected["stop_reason"]
    assert attempt["failure"] == str(error)
    assert error.summary == expected
    assert attempt["degenerate"] == expected
    assert metadata["degenerate"] == expected


def test_publish_below_confidence_stop_completes(tmp_path, layout):
    frames = layout[:2]
    marker = publish(
        tmp_path,
        frames,
        [(frames[0], [LOW, CAR, MID, EDGE, BELOW]), (frames[1], [CAR])],
        "stop-accounting",
        on_detection=DegenerateTracker().observe,
    )
    valid, rejected = _saved(tmp_path / FIRST)
    assert valid == [(FIRST, 1, "car", 0.6), (FIRST, 2, "car", 0.6)]
    assert rejected == [
        (FIRST, 1, 1, "truck", 7, 0.005),
        (FIRST, 1, 3, "motorcycle", 3, 0.01),
        (FIRST, 1, 4, "bus", 5, 0.1),
        (FIRST, 1, 5, "bus", 5, BELOW_04),
    ]
    assert marker["counts"] == {"frames": 2, "detections": 2, "frames_at_cap": 0}
    assert marker["degenerate"] == {
        "count": 4,
        "rate": 4 / 6,
        "by_label": {"car": 0, "motorcycle": 1, "bus": 2, "truck": 1},
        "by_confidence_band": {
            "<0.01": 1,
            "[0.01,0.1)": 1,
            "[0.1,0.4)": 2,
            "[0.4,1]": 0,
        },
    }


def test_confidence_trigger_is_saved_and_restart_preserves_attempt(
    tmp_path, layout, worker
):
    m1, run = _full_inputs(tmp_path)
    full = run / "full"
    seen = _script(
        worker,
        {
            f"{FIRST}:1": [CAR, LOW],
            f"{SECOND}:1": [MID],
            f"{SECOND}:2": [BUS, BELOW, AT_LIMIT, CAR, LOW],
        },
    )
    with pytest.raises(DegenerateStopError) as stopped:
        collect(m1, run, "full", worker)
    assert seen == [f"{FIRST}:{n}" for n in range(1, 51)] + [
        f"{SECOND}:1",
        f"{SECOND}:2",
    ]
    interrupted, (valid, rejected) = _interrupted(full, [_first_ledger(0, 1)])
    _assert_stop(
        interrupted,
        stopped.value,
        _summary(
            2,
            4,
            6,
            labels={"car": 1, "motorcycle": 1, "bus": 1, "truck": 1},
            bands={"<0.01": 1, "[0.01,0.1)": 1, "[0.1,0.4)": 1, "[0.4,1]": 1},
            stop_reason="degenerate_confidence_gte_0.4",
        ),
    )
    assert valid == [(SECOND, 2, "bus", 0.8)]
    original_marker = (full / FIRST / "complete.json").read_bytes()

    # Restart discards the partial files; compare their captured rows after checking recovery.
    restarted = _script(worker, {f"{SECOND}:1": [EDGE, BUS]})
    complete = collect(m1, run, "full", worker)
    assert restarted == [f"{SECOND}:{n}" for n in range(1, 51)]
    assert complete["status"] == "complete" and (full / "seal.json").is_file()
    assert not (full / f".{SECOND}.partial").exists()
    assert (full / FIRST / "complete.json").read_bytes() == original_marker
    prior, current = complete["attempts"]
    assert prior == interrupted["attempts"][0]
    final = _summary(
        2, 2, 4, labels={"truck": 1, "bus": 1}, bands={"<0.01": 1, "[0.1,0.4)": 1}
    )
    assert current["degenerate"] == complete["degenerate"] == final
    assert _saved(full / FIRST) == (
        [(FIRST, 1, "car", 0.6)],
        [(FIRST, 1, 2, "truck", 7, 0.005)],
    )
    assert _saved(full / SECOND) == (
        [(SECOND, 1, "bus", 0.8)],
        [(SECOND, 1, 1, "bus", 5, 0.1)],
    )
    assert rejected == [
        (SECOND, 1, 1, "motorcycle", 3, 0.01),
        (SECOND, 2, 2, "bus", 5, BELOW_04),
        (SECOND, 2, 3, "car", 2, 0.4),
    ]


@pytest.mark.parametrize("trigger_kind", ["valid", "degenerate"])
def test_rate_trigger_is_saved_at_boundary(
    tmp_path, layout, monkeypatch, worker, trigger_kind
):
    monkeypatch.setitem(SEQUENCES, FIRST, (1, 166))
    m1, run = _full_inputs(tmp_path)
    full = run / "full"
    full_frame = [CAR] * 300
    script = {f"{FIRST}:{n}": full_frame for n in range(3, 167)}
    script[f"{FIRST}:1"] = [LOW] * 300
    script[f"{FIRST}:2"] = [MID] * 200 + [CAR] * 100
    # The first sequence saves 49,300 valid and 500 degenerate rows.
    if trigger_kind == "valid":
        # 501/49,999 continues; the valid box takes the total to 50,000.
        before, trigger = [CAR] * 198 + [EDGE], BUS
        ledger, valid_total, total = _first_ledger(198, 1), 49_499, 50_000
        valid_rows = [(SECOND, 1, "car", 0.6)] * 198 + [(SECOND, 2, "bus", 0.8)]
        rejected_rows = [(SECOND, 1, 199, "bus", 5, 0.1)]
    else:
        # 500/50,000 continues; the degenerate box takes the rate above 1%.
        before, trigger = [CAR] * 200, EDGE
        ledger, valid_total, total = _first_ledger(200, 0), 49_500, 50_001
        valid_rows = [(SECOND, 1, "car", 0.6)] * 200
        rejected_rows = [(SECOND, 2, 1, "bus", 5, 0.1)]
    script[f"{SECOND}:1"] = before
    # Saving the trailing boxes would dilute the rate below the threshold.
    script[f"{SECOND}:2"] = [trigger] + [CAR] * 200 + [LOW]
    seen = _script(worker, script)

    with pytest.raises(DegenerateStopError) as stopped:
        collect(m1, run, "full", worker)
    assert seen == [f"{FIRST}:{n}" for n in range(1, 167)] + [
        f"{SECOND}:1",
        f"{SECOND}:2",
    ]
    metadata, (valid, rejected) = _interrupted(full, [ledger])
    _assert_stop(
        metadata,
        stopped.value,
        _summary(
            valid_total,
            501,
            total,
            labels={"motorcycle": 200, "bus": 1, "truck": 300},
            bands={"<0.01": 300, "[0.01,0.1)": 200, "[0.1,0.4)": 1},
            stop_reason="degenerate_rate_gt_0.01",
        ),
    )
    first_valid, first_rejected = _saved(full / FIRST)
    assert len(first_valid) == 49_300
    assert first_rejected == (
        [(FIRST, 1, pos, "truck", 7, 0.005) for pos in range(1, 301)]
        + [(FIRST, 2, pos, "motorcycle", 3, 0.01) for pos in range(1, 201)]
    )
    assert (len(first_valid) + len(valid), len(first_rejected) + len(rejected)) == (
        valid_total,
        501,
    )
    assert valid == valid_rows
    assert rejected == rejected_rows


def _fail_first_write(monkeypatch, target):
    real_open = Path.open

    @contextmanager
    def unwritable_file(path, mode, *args, **kwargs):
        with real_open(path, mode, *args, **kwargs) as stream:
            stub = Mock(wraps=stream)
            stub.write.side_effect = OSError("synthetic row write failure")
            yield stub

    def open_file(path, mode="r", *args, **kwargs):
        if path == target and mode == "xb":
            return unwritable_file(path, mode, *args, **kwargs)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)


@pytest.mark.parametrize("filename", ["detections.jsonl", "degenerate.jsonl"])
def test_failed_write_is_excluded_from_saved_counts(
    tmp_path, layout, monkeypatch, worker, filename
):
    m1, run = _full_inputs(tmp_path)
    full = run / "full"
    _fail_first_write(monkeypatch, full / f".{SECOND}.partial" / filename)
    if filename == "detections.jsonl":
        before, failed = EDGE, BUS
        valid_rows, rejected_rows = [], [(SECOND, 1, 1, "bus", 5, 0.1)]
        expected = _summary(
            1, 2, 3, labels={"truck": 1, "bus": 1}, bands={"<0.01": 1, "[0.1,0.4)": 1}
        )
    else:
        before, failed = BUS, EDGE
        valid_rows, rejected_rows = [(SECOND, 1, "bus", 0.8)], []
        expected = _summary(2, 1, 3, labels={"truck": 1}, bands={"<0.01": 1})
    seen = _script(
        worker, {f"{FIRST}:1": [CAR, LOW], f"{SECOND}:1": [before, failed, CAR, LOW]}
    )
    with pytest.raises(OSError, match="synthetic row write failure") as interrupted:
        collect(m1, run, "full", worker)
    assert seen == [f"{FIRST}:{n}" for n in range(1, 51)] + [f"{SECOND}:1"]
    metadata, (valid, rejected) = _interrupted(full, [])
    assert valid == valid_rows and rejected == rejected_rows
    assert _saved(full / FIRST) == (
        [(FIRST, 1, "car", 0.6)],
        [(FIRST, 1, 2, "truck", 7, 0.005)],
    )
    (attempt,) = metadata["attempts"]
    assert attempt["failure"] == str(interrupted.value)
    assert attempt.get("stop_reason") is None
    assert (attempt["degenerate"], metadata["degenerate"]) == (expected, expected)


@pytest.mark.parametrize(
    "fail_at", ["disk_preflight", "open_replacement", "first_decode"]
)
def test_failed_first_sequence_retry_reports_saved_rows(
    tmp_path, layout, monkeypatch, worker, fail_at
):
    from types import SimpleNamespace

    m1, run = _full_inputs(tmp_path)
    full = run / "full"
    partial = full / f".{FIRST}.partial"
    metadata_path = full / "metadata.json"
    unpublished = {"metadata.json", partial.name}
    row_files = {"frames.jsonl", "detections.jsonl", "degenerate.jsonl"}
    seen = _script(worker, {f"{FIRST}:1": [AT_LIMIT]})
    with pytest.raises(DegenerateStopError) as stopped:
        collect(m1, run, "full", worker)
    assert seen == [f"{FIRST}:1"]
    assert {path.name for path in full.iterdir()} == unpublished
    assert {path.name for path in partial.iterdir()} == row_files
    assert _saved(partial) == ([], [(FIRST, 1, 1, "car", 2, 0.4)])
    assert _jsonl(partial / "frames.jsonl") == []
    original_rows = {name: (partial / name).read_bytes() for name in row_files}
    first = json.loads(metadata_path.read_bytes())
    assert first["status"] == "interrupted" and first["sequences"] == {}
    initial = _summary(
        0,
        1,
        1,
        labels={"car": 1},
        bands={"[0.4,1]": 1},
        stop_reason="degenerate_confidence_gte_0.4",
    )
    _assert_stop(first, stopped.value, initial)

    decode_failure = "synthetic first decode failure"
    decode = Mock(side_effect=OSError(decode_failure))
    worker.decode = decode
    if fail_at == "disk_preflight":
        failure = "insufficient disk space"
        monkeypatch.setattr(
            "m3.workers.shutil.disk_usage", lambda path: SimpleNamespace(free=0)
        )
    elif fail_at == "open_replacement":
        failure = "synthetic replacement open failure"
        original_open = Path.open

        def open_file(path, mode="r", *args, **kwargs):
            if path == partial / "degenerate.jsonl" and mode in {"xb", "wb"}:
                raise OSError(failure)
            return original_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_file)
    else:
        failure = decode_failure

    with pytest.raises(OSError, match=failure) as retry_error:
        collect(m1, run, "full", worker)
    assert seen == [f"{FIRST}:1"]
    assert {path.name for path in full.iterdir()} == unpublished
    saved_rows = {path.name: path.read_bytes() for path in partial.iterdir()}
    if fail_at == "disk_preflight":
        decode.assert_not_called()
        assert saved_rows == original_rows
    elif fail_at == "open_replacement":
        decode.assert_not_called()
        assert saved_rows.keys() <= row_files - {"degenerate.jsonl"}
        assert all(data == b"" for data in saved_rows.values())
    else:
        decode.assert_called_once_with(m1 / layout[0].relative_path)
        assert saved_rows == dict.fromkeys(row_files, b"")

    metadata = json.loads(metadata_path.read_bytes())
    assert metadata["status"] == "interrupted" and metadata["sequences"] == {}
    assert metadata["retries"] == 1
    prior, latest = metadata["attempts"]
    assert prior == first["attempts"][0]
    assert latest["failure"] == str(retry_error.value)
    assert latest.get("stop_reason") is None
    labels = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
    bands = {"<0.01": 0, "[0.01,0.1)": 0, "[0.1,0.4)": 0, "[0.4,1]": 0}
    zero = {
        "valid": 0,
        "count": 0,
        "total_saved": 0,
        "rate": None,
        "stop_reason": None,
        "by_label": labels,
        "by_confidence_band": bands,
        "rate_by_label": dict.fromkeys(labels),
        "rate_by_confidence_band": dict.fromkeys(bands),
    }
    assert latest["degenerate"] == zero
    expected = initial if fail_at == "disk_preflight" else zero
    actual = metadata["degenerate"]
    assert (actual["total_saved"], actual["stop_reason"]) == (
        expected["total_saved"],
        expected["stop_reason"],
    )
    assert actual == expected


def test_cleanup_unlink_failure_reports_remaining_detection_rows(
    tmp_path, layout, monkeypatch, worker
):
    m1, run = _full_inputs(tmp_path)
    full = run / "full"
    partial = full / f".{FIRST}.partial"
    metadata_path = full / "metadata.json"
    stop_reason = "degenerate_confidence_gte_0.4"
    seen = _script(worker, {f"{FIRST}:1": [AT_LIMIT]})
    with pytest.raises(DegenerateStopError) as stopped:
        collect(m1, run, "full", worker)
    assert _saved(partial) == ([], [(FIRST, 1, 1, "car", 2, 0.4)])
    trigger = _jsonl(partial / "degenerate.jsonl")
    first = json.loads(metadata_path.read_bytes())
    _assert_stop(
        first,
        stopped.value,
        _summary(
            0,
            1,
            1,
            labels={"car": 1},
            bands={"[0.4,1]": 1},
            stop_reason=stop_reason,
        ),
    )

    order = {"degenerate.jsonl": 0, "frames.jsonl": 1, "detections.jsonl": 2}
    real_iterdir, real_unlink = Path.iterdir, Path.unlink
    failure = "synthetic empty ledger unlink failure"

    def ordered_entries(path):
        entries = real_iterdir(path)
        if path == partial:
            return iter(
                sorted(entries, key=lambda entry: order.get(entry.name, len(order)))
            )
        return entries

    def fail_ledger_unlink(path, *args, **kwargs):
        if path.name == "frames.jsonl" and path.is_relative_to(full):
            assert path.read_bytes() == b""
            raise OSError(failure)
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as cleanup_fault:
        cleanup_fault.setattr(Path, "iterdir", ordered_entries)
        cleanup_fault.setattr(Path, "unlink", fail_ledger_unlink)
        with pytest.raises(OSError, match=failure) as retry_error:
            collect(m1, run, "full", worker)

    assert seen == [f"{FIRST}:1"]
    assert not (full / FIRST).exists() and not (full / "seal.json").exists()
    metadata = json.loads(metadata_path.read_bytes())
    assert metadata["status"] == "interrupted" and metadata["sequences"] == {}
    prior, latest = metadata["attempts"]
    assert prior == first["attempts"][0]
    assert latest["failure"] == str(retry_error.value)
    assert all(not _jsonl(file) for file in full.rglob("detections.jsonl"))
    remaining = [row for file in full.rglob("degenerate.jsonl") for row in _jsonl(file)]
    assert remaining in ([], trigger)

    # Either cleanup kept the trigger intact or its row no longer contributes to the run.
    fields = ("valid", "count", "total_saved", "rate", "stop_reason")
    empty = (0, 0, 0, None, None)
    expected = (0, 1, 1, 1.0, stop_reason) if remaining else empty
    assert tuple(latest["degenerate"][key] for key in fields) == empty
    assert tuple(metadata["degenerate"][key] for key in fields) == expected


def test_failed_cleanup_does_not_count_orphaned_detection_stream(
    tmp_path, layout, monkeypatch, worker
):
    m1, run = _full_inputs(tmp_path)
    full = run / "full"
    partial = full / f".{FIRST}.partial"
    metadata_path = full / "metadata.json"
    seen = _script(worker, {f"{FIRST}:1": [CAR, AT_LIMIT]})
    with pytest.raises(DegenerateStopError) as stopped:
        collect(m1, run, "full", worker)
    assert _saved(partial) == ([(FIRST, 1, "car", 0.6)], [(FIRST, 1, 2, "car", 2, 0.4)])
    first = json.loads(metadata_path.read_bytes())
    _assert_stop(
        first,
        stopped.value,
        _summary(
            1,
            1,
            2,
            labels={"car": 1},
            bands={"[0.4,1]": 1},
            stop_reason="degenerate_confidence_gte_0.4",
        ),
    )

    original = {
        name: (partial / name).read_bytes()
        for name in ("detections.jsonl", "degenerate.jsonl")
    }
    real_unlink = Path.unlink
    removed = set()
    failure = "synthetic second detection stream unlink failure"

    def fail_second_stream(path, *args, **kwargs):
        is_stream = path.name in original and path.is_relative_to(full)
        if is_stream and removed:
            raise OSError(failure)
        real_unlink(path, *args, **kwargs)
        if is_stream:
            removed.add(path.name)

    with monkeypatch.context() as cleanup_fault:
        cleanup_fault.setattr(Path, "unlink", fail_second_stream)
        with pytest.raises(OSError, match=failure) as retry_error:
            collect(m1, run, "full", worker)

    (survivor,) = (
        path for name in original for path in full.rglob(name) if path.stat().st_size
    )
    assert {survivor.name} == original.keys() - removed
    assert survivor.read_bytes() == original[survivor.name]
    assert seen == [f"{FIRST}:1"]
    assert not (full / FIRST).exists() and not (full / "seal.json").exists()
    metadata = json.loads(metadata_path.read_bytes())
    assert metadata["status"] == "interrupted" and metadata["sequences"] == {}
    prior, latest = metadata["attempts"]
    assert prior == first["attempts"][0]
    assert (
        latest["failure"] == str(retry_error.value)
        and latest.get("stop_reason") is None
    )
    fields = ("valid", "count", "total_saved", "rate", "stop_reason")
    for summary in (latest["degenerate"], metadata["degenerate"]):
        assert tuple(summary[key] for key in fields) == (0, 0, 0, None, None)
