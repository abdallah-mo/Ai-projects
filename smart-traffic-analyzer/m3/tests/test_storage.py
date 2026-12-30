import json
import math
from types import SimpleNamespace

import pytest

from m3.metadata import MAX_DET, RAM_BUDGET, Resources, digest, line, load_json, sealed
from m3.runtime import FloatDetector
from m3.storage import Prediction, publish, rows, verify_sequence
from m3.workers import collect, project_cost, verify_collection

CAR = Prediction("car", 0.01234567890123456, 0.125, 1.75, 960.5, 540.25)
BUS = Prediction("bus", CAR.confidence, 0.1, 2.0, 4.5, 6.0)


def test_jsonl_round_trip_empty_frames_offsets_ties_and_duplicates(tmp_path, layout):
    frames = layout[:3]
    results = [(frames[0], [BUS, CAR, BUS]), (frames[1], []), (frames[2], [CAR])]
    marker = publish(tmp_path, frames, results, "test")
    directory = tmp_path / frames[0].sequence
    assert list(rows(directory, frames)) == results
    assert marker == verify_sequence(directory, frames, "test")
    assert marker["counts"] == {"frames": 3, "detections": 4, "frames_at_cap": 0}
    for name in ("frames.jsonl", "detections.jsonl"):
        assert marker["sha256"][name] == digest(directory / name)
    ledger = [
        json.loads(row)
        for row in (directory / "frames.jsonl").read_bytes().splitlines()
    ]
    assert [(r["frame_num"], r["count"], r["offset"]) for r in ledger] == [
        (1, 3, 0),
        (2, 0, 3),
        (3, 1, 3),
    ]
    records = [
        json.loads(row)
        for row in (directory / "detections.jsonl").read_bytes().splitlines()
    ]
    assert records[1] == dict(
        sequence="MVI_00001",
        frame_num=1,
        label="car",
        confidence=CAR.confidence,
        x1=0.125,
        y1=1.75,
        x2=960.5,
        y2=540.25,
    )
    assert all(
        type(records[1][k]) is float for k in ("confidence", "x1", "y1", "x2", "y2")
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("label", "others"),
        ("confidence", -0.1),
        ("confidence", 1.1),
        ("confidence", math.nan),
        ("confidence", True),
        ("x1", 1),
        ("x2", math.inf),
        ("y1", -math.inf),
        ("x1", 960.0),
        ("y2", 1.0),
    ],
)
def test_invalid_detection(field, value):
    values = dict(label="car", confidence=0.5, x1=0.0, x2=961.0, y1=1.0, y2=10.0)
    values[field] = value
    with pytest.raises(ValueError):
        Prediction(**values)


def test_cap_is_counted_without_deduplication(tmp_path, layout):
    marker = publish(tmp_path, layout[:1], [(layout[0], [CAR] * MAX_DET)], "test")
    assert marker["counts"]["frames_at_cap"] == 1
    assert marker["counts"]["detections"] == 300


@pytest.mark.parametrize("keys", [(0,), (0, 0), (0, 1, 2), (1, 0), (0, 50)])
def test_atomic_publication_rejects_wrong_frame_stream(tmp_path, layout, keys):
    with pytest.raises(ValueError):
        publish(tmp_path, layout[:2], [(layout[k], []) for k in keys], "test")
    assert not (tmp_path / layout[0].sequence).exists()


@pytest.mark.parametrize(
    "error", ["duplicate", "extra", "missing", "offset", "wrong_detection", "orphan"]
)
def test_ledger_reconciliation_independent_of_hash(tmp_path, layout, error):
    frames = layout[:2]
    publish(tmp_path, frames, [(f, [BUS]) for f in frames], "test")
    directory = tmp_path / frames[0].sequence
    path = directory / (
        "detections.jsonl" if error in ("orphan", "wrong_detection") else "frames.jsonl"
    )
    records = [json.loads(row) for row in path.read_bytes().splitlines()]
    if error in ("duplicate", "wrong_detection"):
        records[1]["frame_num"] = 1
    elif error == "missing":
        records.pop()
    elif error == "offset":
        records[1]["offset"] = 0
    else:
        records.append(records[-1])
    path.write_bytes(b"".join(map(line, records)))
    with pytest.raises(ValueError):
        list(rows(directory, frames))


def test_restart_preserves_first_sequence_and_discards_partial(prepared, worker):
    c = prepared
    calls = []

    def interrupt(token):
        calls.append(token)
        if token == "MVI_00002:3":
            raise InterruptedError("synthetic interruption")
        return [CAR]

    worker.detector.detect = interrupt
    with pytest.raises(InterruptedError):
        collect(c.m1, c.run, "full", worker)
    full = c.run / "full"
    assert len(calls) == 53
    first = full / "MVI_00001" / "complete.json"
    original = first.read_bytes()
    assert (full / ".MVI_00002.partial").is_dir()
    assert not (full / "MVI_00002").exists() and not (full / "seal.json").exists()
    assert load_json(full / "metadata.json")["status"] == "interrupted"
    (full / ".metadata.json.pending").write_bytes(b"{")
    calls.clear()
    worker.environment["device"] = "changed"
    with pytest.raises(ValueError, match="configuration"):
        collect(c.m1, c.run, "full", worker)
    worker.environment["device"] = "cpu"
    worker.detector.detect = lambda token: calls.append(token) or [BUS]
    data = collect(c.m1, c.run, "full", worker)
    assert calls == [f"MVI_00002:{i}" for i in range(1, 51)]
    assert first.read_bytes() == original
    assert not (full / ".MVI_00002.partial").exists()
    assert not (full / ".metadata.json.pending").exists()
    assert data["retries"] == 1 and len(data["attempts"]) == 2
    assert data == sealed(full)
    assert all(boxes == [BUS] for _, boxes in rows(full / "MVI_00002", c.frames[50:]))
    assert collect(c.m1, c.run, "full", worker) == data
    assert len(calls) == 50


@pytest.mark.parametrize("corrupt", ["rows", "marker", "metadata", "missing", "extra"])
def test_sealed_resume_detects_corruption(prepared, worker, corrupt):
    c = prepared
    collect(c.m1, c.run, "full", worker)
    full = c.run / "full"
    seq = full / "MVI_00001"
    if corrupt == "rows":
        (seq / "detections.jsonl").write_bytes(b"{}\n")
    elif corrupt == "marker":
        (seq / "complete.json").write_bytes(b"{}\n")
    elif corrupt == "metadata":
        (full / "metadata.json").write_bytes(b"{}\n")
    elif corrupt == "missing":
        seq.rename(c.run / "moved")
    else:
        (full / "MVI_00003").mkdir()
    with pytest.raises(ValueError):
        collect(c.m1, c.run, "full", worker)


def test_pilot_and_full_are_distinct_and_metadata_is_reproducible(prepared, worker):
    c = prepared
    calls = []
    worker.detector.detect = lambda token: calls.append(token) or []
    pilot = collect(c.m1, c.run, "pilot", worker)
    assert calls == [f"{f.sequence}:{f.frame_num}" for f in c.frames[1::2]]
    assert not (c.run / "full").exists() and not (c.run / "scores").exists()
    assert verify_collection(c.run, "pilot")[0] == pilot
    assert pilot["config"]["requested"]["conf"] == 0.001
    assert pilot["config"]["inputs_sha256"] == {
        "sample": c.receipt["inputs_sha256"]["sample"]
    }
    assert pilot["start_utc"] <= pilot["end_utc"]
    assert pilot["attempts"][0]["resource_peaks"] == {"synthetic": True}
    assert pilot["resolved"] == worker.inspect()
    calls.clear()
    collect(c.m1, c.run, "full", worker)
    assert len(calls) == 100
    assert verify_collection(c.run, "pilot")[0] == pilot


def test_pilot_projection_uses_sequence_lengths_and_fixed_overhead(layout):
    data = {
        "config": {"purpose": "pilot"},
        "status": "complete",
        "attempts": [{"startup_s": 1.0}],
        "sequences": {},
    }
    for name, duration in (("MVI_00001", 2), ("MVI_00002", 4)):
        data["sequences"][name] = {
            "finalization_s": 0.5,
            "marker": {
                "processing_s": duration,
                "counts": {"frames": 25},
                "bytes": 100,
            },
        }
    assert project_cost(data) == {
        "projected_full_collection_s": 14,
        "projected_full_jsonl_bytes": 400,
    }


def test_invalid_runtime_change_prevents_publication(prepared, worker):
    observations = iter([{"threads": 1}, {"threads": 2}])
    worker.inspect = lambda: next(observations)
    with pytest.raises(ValueError, match="settings changed"):
        collect(prepared.m1, prepared.run, "pilot", worker)
    assert not (prepared.run / "pilot" / "MVI_00001").exists()


def test_weight_verification_callback_blocks_seal_on_change(prepared, worker):
    checks = []

    def verify():
        checks.append("checked")
        if len(checks) == 2:
            raise ValueError("synthetic hash mismatch")

    worker.verify_weights = verify
    with pytest.raises(ValueError, match="hash mismatch"):
        collect(prepared.m1, prepared.run, "pilot", worker)
    assert len(checks) == 2 and not (prepared.run / "pilot" / "seal.json").exists()


def test_stop_on_insufficient_disk_before_first_frame(prepared, worker, monkeypatch):
    monkeypatch.setattr(
        "m3.workers.shutil.disk_usage", lambda folder: SimpleNamespace(free=0)
    )
    worker.decode = lambda path: pytest.fail("frame read with insufficient disk space")
    with pytest.raises(OSError, match="insufficient disk"):
        collect(prepared.m1, prepared.run, "full", worker)
    assert not (prepared.run / "full" / "seal.json").exists()


def test_resource_peaks_and_ram_stop_with_stub_counters():
    memory = SimpleNamespace(peak_wset=300, rss=100)
    system = SimpleNamespace(total=1000, available=600)
    clock = SimpleNamespace(current=1000)
    stub = SimpleNamespace(
        Process=lambda: SimpleNamespace(memory_info=lambda: memory),
        virtual_memory=lambda: system,
        cpu_freq=lambda: clock,
    )
    observe = Resources(stub)
    observe()
    clock.current = 800
    system.available = 800
    memory.peak_wset = 350
    peaks = observe()
    assert peaks["process_bytes"] == 350 and peaks["system_bytes"] == 400
    assert (peaks["cpu_min_mhz"], peaks["cpu_max_mhz"]) == (800, 1000)
    memory.peak_wset = RAM_BUDGET + 1
    with pytest.raises(MemoryError):
        observe()


def test_restart_never_deletes_unknown_partial_contents(tmp_path, layout):
    directory = tmp_path / ".MVI_00001.partial"
    directory.mkdir()
    token = directory / "foreign.txt"
    token.write_bytes(b"keep")
    with pytest.raises(ValueError, match="unexpected file"):
        publish(tmp_path, layout[:1], [(layout[0], [])], "test")
    assert token.read_bytes() == b"keep"


def test_float_adapter_preserves_classes_fractions_and_low_scores():
    def column(values):
        return SimpleNamespace(tolist=lambda: values)

    boxes = SimpleNamespace(
        cls=column([7, 3, 5, 2]),
        conf=column([0.002, 0.4, 0.5, 0.75]),
        xyxy=column([[0.75, 1, 9.5, 4]] * 4),
    )
    stub = SimpleNamespace(predict=lambda image, **opts: [SimpleNamespace(boxes=boxes)])
    result = FloatDetector(stub, {}).detect("synthetic")
    assert [p.label for p in result] == ["truck", "motorcycle", "bus", "car"]
    assert result[0] == Prediction("truck", 0.002, 0.75, 1.0, 9.5, 4.0)
    boxes.cls = column([1])
    with pytest.raises(ValueError, match="unexpected class"):
        FloatDetector(stub, {}).detect("synthetic")
