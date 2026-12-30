"""Synthetic tests for degenerate detection routing, JSONL reconciliation, resume and stops."""

import json
import math
from types import SimpleNamespace

import pytest

from m3.metadata import MAX_DET, digest, line, load_json, sealed
from m3.paths import SEQUENCES, encode, expected_frames, split
from m3.runtime import FloatDetector, make_returned_detection
from m3.storage import (
    CONFIDENCE_BANDS,
    DEGENERATE_REASONS,
    FILES,
    DegenerateDetection,
    DegenerateStopError,
    DegenerateTracker,
    Prediction,
    confidence_band,
    decode_coord,
    encode_coord,
    publish,
    rows,
    sequence_rows,
    verify_sequence,
)
from m3.workers import _check_space, collect, verify_collection

CAR_VALID = Prediction("car", 0.25, 10.0, 20.0, 50.0, 60.0)
BUS_VALID = Prediction("bus", 0.35, 100.0, 120.0, 200.0, 240.0)
OBS_X1 = 123.125
OBS_X2 = 456.875
OBS_DEGEN = DegenerateDetection(
    "car", 2, 0.05, OBS_X1, 540.0, OBS_X2, 540.0, "nonpositive_clipped_height"
)


def _column(values):
    return SimpleNamespace(tolist=lambda: values)


def _detector(cls_ids, confs, coords):
    boxes = SimpleNamespace(
        cls=_column(cls_ids), conf=_column(confs), xyxy=_column(coords)
    )
    model = SimpleNamespace(
        predict=lambda image, **opts: [SimpleNamespace(boxes=boxes)]
    )
    return FloatDetector(model, {})


def _setup_run(frames, tmp_path):
    """Build path-only inputs and plain text frame tokens without XML or manifest CSV."""
    m1 = tmp_path / "m1"
    run = tmp_path / "m3" / "synthetic"
    inputs = run / "inputs"
    inputs.mkdir(parents=True)
    for frame in frames:
        path = m1 / frame.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{frame.sequence}:{frame.frame_num}", encoding="ascii")
    for name, subset in split(frames).items():
        (inputs / f"{name}.txt").write_bytes(encode(subset))
    return SimpleNamespace(m1=m1, run=run, frames=frames)


@pytest.fixture
def run_env(layout, tmp_path):
    return _setup_run(layout, tmp_path)


def _recompute_marker(directory, config_id="test"):
    marker = load_json(directory / "complete.json")
    marker["config_sha256"] = config_id
    marker["sha256"] = {name: digest(directory / name) for name in FILES}
    marker["bytes"] = sum((directory / name).stat().st_size for name in FILES)
    (directory / "complete.json").write_bytes(line(marker))


def test_collapsed_bottom_edge_routes_to_degenerate(tmp_path, layout):
    # Synthetic fractional coordinates with both vertical edges clipped to 540.
    detector = _detector([2.0], [0.05], [[OBS_X1, 540.0, OBS_X2, 540.0]])
    returned = detector.detect("synthetic")
    assert returned == [OBS_DEGEN]
    assert isinstance(returned[0], DegenerateDetection)
    assert returned[0].coco_id == 2
    with pytest.raises(ValueError):
        Prediction("car", 0.05, OBS_X1, 540.0, OBS_X2, 540.0)

    frames = layout[:1]
    marker = publish(tmp_path, frames, [(frames[0], returned)], "test")
    directory = tmp_path / frames[0].sequence
    assert (directory / "detections.jsonl").read_bytes() == b""
    assert list(rows(directory, frames)) == [(frames[0], [])]
    degen_row = json.loads((directory / "degenerate.jsonl").read_bytes())
    assert degen_row == {
        "sequence": "MVI_00001",
        "frame_num": 1,
        "position": 1,
        "label": "car",
        "coco_id": 2,
        "confidence": 0.05,
        "x1": OBS_X1,
        "y1": 540.0,
        "x2": OBS_X2,
        "y2": 540.0,
        "reason": "nonpositive_clipped_height",
    }
    assert marker["counts"] == {"frames": 1, "detections": 0, "frames_at_cap": 0}
    assert marker["degenerate"]["count"] == 1
    assert marker["degenerate"]["by_label"] == {
        "car": 1,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }
    assert marker["degenerate"]["by_confidence_band"] == {
        "<0.01": 0,
        "[0.01,0.1)": 1,
        "[0.1,0.4)": 0,
        "[0.4,1]": 0,
    }
    assert marker["degenerate"]["rate"] == 1.0


@pytest.mark.parametrize(
    "coords,reason",
    [
        (
            (960.0, 10.0, 970.0, 20.0),
            "nonpositive_clipped_width",
        ),  # at/beyond right edge
        (
            (961.0, 10.0, 970.0, 20.0),
            "nonpositive_clipped_width",
        ),  # strictly beyond right edge
        ((-10.0, 10.0, 0.0, 20.0), "nonpositive_clipped_width"),  # at/beyond left edge
        (
            (-10.0, 10.0, -1.0, 20.0),
            "nonpositive_clipped_width",
        ),  # strictly beyond left edge
        ((10.0, -10.0, 20.0, 0.0), "nonpositive_clipped_height"),  # at/beyond top edge
        (
            (10.0, -10.0, 20.0, -1.0),
            "nonpositive_clipped_height",
        ),  # strictly beyond top edge
        (
            (10.0, 540.0, 20.0, 550.0),
            "nonpositive_clipped_height",
        ),  # at/beyond bottom edge
        ((100.0, 10.0, 100.0, 20.0), "nonpositive_clipped_width"),  # zero width
        ((100.0, 10.0, 90.0, 20.0), "nonpositive_clipped_width"),  # negative width
        ((10.0, 20.0, 30.0, 20.0), "nonpositive_clipped_height"),  # zero height
        ((960.0, 540.0, 960.0, 540.0), "nonpositive_clipped_width_and_height"),
    ],
)
def test_edge_and_zero_extent_boxes_are_degenerate(coords, reason):
    det = make_returned_detection(7, 0.02, coords)
    assert isinstance(det, DegenerateDetection)
    assert det.label == "truck" and det.coco_id == 7 and det.reason == reason


@pytest.mark.parametrize(
    "coords",
    [
        (0.0, 0.0, 960.0, 540.0),
        (0.0, 0.0, 1.0, 1.0),
        (959.0, 539.0, 960.0, 540.0),
        (-5.0, -5.0, 0.5, 0.5),
        (959.5, 539.5, 965.0, 545.0),
    ],
)
def test_touching_edge_positive_clipped_area_is_valid(coords):
    det = make_returned_detection(5, 0.5, coords)
    assert det == Prediction("bus", 0.5, *coords)


def test_nonfinite_coordinate_reversible_strict_json_encoding(tmp_path, layout):
    neg_nan = math.copysign(math.nan, -1.0)
    boxes = [
        make_returned_detection(2, 0.01, (math.nan, 12.5, 34.25, 40.0)),
        make_returned_detection(3, 0.02, (1.0, neg_nan, math.inf, -math.inf)),
    ]
    frames = layout[:1]
    publish(tmp_path, frames, [(frames[0], boxes)], "test")
    directory = tmp_path / frames[0].sequence
    raw_lines = (directory / "degenerate.jsonl").read_bytes().splitlines()
    assert b"NaN" not in raw_lines[0] and b"Infinity" not in raw_lines[1]
    first, second = json.loads(raw_lines[0]), json.loads(raw_lines[1])
    assert first["x1"] == {"nonfinite": "nan"}
    assert first["y1"] == 12.5 and first["x2"] == 34.25 and first["y2"] == 40.0
    assert second["x1"] == 1.0
    assert second["y1"] == {"nonfinite": "-nan"}
    assert second["x2"] == {"nonfinite": "inf"}
    assert second["y2"] == {"nonfinite": "-inf"}

    ((frame, valid, rejected),) = list(sequence_rows(directory, frames))
    assert frame == frames[0] and valid == []
    (pos1, d1), (pos2, d2) = rejected
    assert (pos1, pos2) == (1, 2)
    assert math.isnan(d1.x1) and math.copysign(1.0, d1.x1) == 1.0
    assert (d1.y1, d1.x2, d1.y2) == (12.5, 34.25, 40.0)
    assert math.isnan(d2.y1) and math.copysign(1.0, d2.y1) == -1.0
    assert d2.x2 == math.inf and d2.y2 == -math.inf

    for bad in (
        math.nan,
        math.inf,
        -math.inf,
        1,
        {"nonfinite": "unknown"},
        {"nonfinite": "nan", "x": 1},
    ):
        with pytest.raises(ValueError):
            decode_coord(bad)
    assert encode_coord(12.5) == 12.5


@pytest.mark.parametrize(
    "cls_id,conf,coords",
    [
        (1, 0.5, (10.0, 10.0, 10.0, 20.0)),
        (2.5, 0.5, (10.0, 10.0, 10.0, 20.0)),
        (True, 0.5, (10.0, 10.0, 10.0, 20.0)),
        (math.nan, 0.5, (10.0, 10.0, 10.0, 20.0)),
        ("2", 0.5, (10.0, 10.0, 10.0, 20.0)),
        (2, -0.01, (10.0, 10.0, 10.0, 20.0)),
        (2, 1.01, (10.0, 10.0, 10.0, 20.0)),
        (2, math.nan, (10.0, 10.0, 10.0, 20.0)),
        (2, math.inf, (10.0, 10.0, 10.0, 20.0)),
        (2, True, (10.0, 10.0, 10.0, 20.0)),
        (2, 0.5, (10.0, 10.0, 10.0)),
        (2, 0.5, (10.0, 10.0, 10.0, 20.0, 30.0)),
        (2, 0.5, (True, 10.0, 10.0, 20.0)),
        (2, 0.5, ("10.0", 10.0, 10.0, 20.0)),
    ],
)
def test_strict_validation_rejects_non_geometry_violations(cls_id, conf, coords):
    with pytest.raises(ValueError):
        make_returned_detection(cls_id, conf, coords)


def test_degenerate_dataclass_strict_schema_and_missing_boxes():
    with pytest.raises(ValueError):
        DegenerateDetection(
            "car", 5, 0.1, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
        )
    with pytest.raises(ValueError):
        DegenerateDetection(
            "car", 2, 0.1, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_height"
        )
    with pytest.raises(ValueError):
        DegenerateDetection(
            "car", 2, 0.1, 10.0, 10.0, 20.0, 20.0, "nonpositive_clipped_width"
        )
    with pytest.raises(ValueError):
        DegenerateDetection(
            "car", 2, math.nan, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
        )
    with pytest.raises(ValueError):
        DegenerateDetection(
            "car", 2, 1.5, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
        )
    stub = SimpleNamespace(predict=lambda image, **opts: [SimpleNamespace(boxes=None)])
    with pytest.raises(ValueError, match="missing detection output"):
        FloatDetector(stub, {}).detect("synthetic")


def test_valid_order_positions_offsets_and_no_backfill_at_cap(tmp_path, layout):
    frames = layout[:3]
    degen_2 = DegenerateDetection(
        "truck", 7, 0.005, 960.0, 10.0, 970.0, 20.0, "nonpositive_clipped_width"
    )
    cap_frame = [CAR_VALID] * 298 + [OBS_DEGEN, degen_2]
    results = [
        (frames[0], [OBS_DEGEN, CAR_VALID, degen_2, BUS_VALID]),
        (frames[1], []),
        (frames[2], cap_frame),
    ]
    marker = publish(tmp_path, frames, results, "test")
    directory = tmp_path / frames[0].sequence
    assert marker["counts"] == {"frames": 3, "detections": 300, "frames_at_cap": 1}
    assert marker["degenerate"] == {
        "count": 4,
        "by_label": {"car": 2, "motorcycle": 0, "bus": 0, "truck": 2},
        "by_confidence_band": {
            "<0.01": 2,
            "[0.01,0.1)": 2,
            "[0.1,0.4)": 0,
            "[0.4,1]": 0,
        },
        "rate": 4 / 304,
    }
    ledger = [
        json.loads(raw)
        for raw in (directory / "frames.jsonl").read_bytes().splitlines()
    ]
    assert [
        (
            r["frame_num"],
            r["count"],
            r["offset"],
            r["degenerate_count"],
            r["degenerate_offset"],
        )
        for r in ledger
    ] == [(1, 2, 0, 2, 0), (2, 0, 2, 0, 2), (3, 298, 2, 2, 2)]
    assert list(rows(directory, frames)) == [
        (frames[0], [CAR_VALID, BUS_VALID]),
        (frames[1], []),
        (frames[2], [CAR_VALID] * 298),
    ]
    degen_positions = [
        [pos for pos, _ in rejected]
        for _, _, rejected in sequence_rows(directory, frames)
    ]
    assert degen_positions == [[1, 3], [], [299, 300]]


@pytest.mark.parametrize(
    "error",
    [
        "missing_valid",
        "extra_valid",
        "mismatched_valid",
        "missing_degen",
        "extra_degen",
        "mismatched_degen",
        "bad_position_zero",
        "bad_position_dup",
        "bad_position_oob",
        "bad_degen_offset",
        "bad_degen_count",
        "raw_nan",
        "bad_token",
        "missing_file",
    ],
)
def test_reconciliation_covers_both_files_even_after_rehash(tmp_path, layout, error):
    frames = layout[:2]
    degen_b = DegenerateDetection(
        "bus", 5, 0.02, -5.0, 0.0, 0.0, 10.0, "nonpositive_clipped_width"
    )
    publish(
        tmp_path,
        frames,
        [(frames[0], [CAR_VALID, OBS_DEGEN]), (frames[1], [BUS_VALID, degen_b])],
        "test",
    )
    directory = tmp_path / frames[0].sequence
    if error == "missing_file":
        (directory / "degenerate.jsonl").unlink()
        with pytest.raises(ValueError):
            verify_sequence(directory, frames, "test")
        return
    if error in ("missing_valid", "extra_valid", "mismatched_valid"):
        target = directory / "detections.jsonl"
    elif error in ("bad_degen_offset", "bad_degen_count"):
        target = directory / "frames.jsonl"
    else:
        target = directory / "degenerate.jsonl"

    if error == "bad_position_dup":
        dup_dir = tmp_path / "dup"
        dup_dir.mkdir()
        publish(
            dup_dir, frames[:1], [(frames[0], [CAR_VALID, OBS_DEGEN, degen_b])], "test"
        )
        directory = dup_dir / frames[0].sequence
        target = directory / "degenerate.jsonl"
        records = [json.loads(r) for r in target.read_bytes().splitlines()]
        records[1]["position"] = records[0]["position"]
        target.write_bytes(b"".join(map(line, records)))
        _recompute_marker(directory)
        with pytest.raises(ValueError, match="return position"):
            verify_sequence(directory, frames[:1], "test")
        return

    if error == "raw_nan":
        raw = target.read_bytes().replace(str(OBS_X1).encode(), b"NaN", 1)
        target.write_bytes(raw)
    else:
        records = [json.loads(r) for r in target.read_bytes().splitlines()]
        if error in ("missing_valid", "missing_degen"):
            records.pop()
        elif error in ("extra_valid", "extra_degen"):
            records.append(records[-1])
        elif error in ("mismatched_valid", "mismatched_degen"):
            records[1]["frame_num"] = 1
        elif error == "bad_position_zero":
            records[0]["position"] = 0
        elif error == "bad_position_oob":
            records[0]["position"] = 3
        elif error == "bad_degen_offset":
            records[1]["degenerate_offset"] = 0
        elif error == "bad_degen_count":
            records[1]["degenerate_count"] = 2
        elif error == "bad_token":
            records[0]["x1"] = {"nonfinite": "bogus"}
        target.write_bytes(b"".join(map(line, records)))
    _recompute_marker(directory)
    with pytest.raises(ValueError):
        verify_sequence(directory, frames, "test")


@pytest.mark.parametrize(
    "filename,mutation",
    [
        ("detections.jsonl", "truncate"),
        ("detections.jsonl", "append"),
        ("detections.jsonl", "flip"),
        ("degenerate.jsonl", "truncate"),
        ("degenerate.jsonl", "append"),
        ("degenerate.jsonl", "flip"),
        ("frames.jsonl", "append"),
    ],
)
def test_atomic_publication_blocks_staged_mismatch_against_intended_stream(
    tmp_path, layout, monkeypatch, filename, mutation
):
    import m3.storage as storage_mod

    frames = layout[:2]
    partial = tmp_path / f".{frames[0].sequence}.partial"
    original_digest = storage_mod.digest
    mutated = False

    def tamper_before_hash(path):
        nonlocal mutated
        if not mutated:
            mutated = True
            target = partial / filename
            data = target.read_bytes()
            assert data
            if mutation == "truncate":
                target.write_bytes(b"")
            elif mutation == "append":
                target.write_bytes(data + data)
            else:
                changed = data.replace(b'"car"', b'"bus"', 1)
                assert changed != data
                target.write_bytes(changed)
        return original_digest(path)

    monkeypatch.setattr(storage_mod, "digest", tamper_before_hash)
    with pytest.raises(ValueError, match="intended stream"):
        publish(
            tmp_path,
            frames,
            [(frames[0], [CAR_VALID, OBS_DEGEN]), (frames[1], [])],
            "test",
        )
    assert mutated and not (tmp_path / frames[0].sequence).exists()


def test_partial_degenerate_file_removed_on_restart_but_foreign_kept(tmp_path, layout):
    frames = layout[:1]
    partial = tmp_path / f".{frames[0].sequence}.partial"
    partial.mkdir()
    (partial / "degenerate.jsonl").write_bytes(b"stale partial\n")
    publish(tmp_path, frames, [(frames[0], [OBS_DEGEN])], "test")
    assert (tmp_path / frames[0].sequence).is_dir() and not partial.exists()

    other = layout[50:51]
    other_partial = tmp_path / f".{other[0].sequence}.partial"
    other_partial.mkdir()
    foreign = other_partial / "keep.txt"
    foreign.write_bytes(b"keep")
    with pytest.raises(ValueError, match="unexpected file"):
        publish(tmp_path, other, [(other[0], [])], "test")
    assert foreign.read_bytes() == b"keep"


def test_resume_covers_both_files_and_preserves_interrupted_counts(run_env, worker):
    degen_low = DegenerateDetection(
        "truck", 7, 0.005, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
    )
    calls = []

    def first_attempt(token):
        calls.append(token)
        if token == "MVI_00001:1":
            return [CAR_VALID, OBS_DEGEN]
        if token == "MVI_00002:1":
            return [degen_low]
        if token == "MVI_00002:2":
            raise InterruptedError("synthetic interruption")
        return []

    worker.detector.detect = first_attempt
    with pytest.raises(InterruptedError):
        collect(run_env.m1, run_env.run, "full", worker)

    full = run_env.run / "full"
    meta = load_json(full / "metadata.json")
    assert meta["status"] == "interrupted"
    assert meta["degenerate"]["valid"] == 1 and meta["degenerate"]["count"] == 2
    assert meta["attempts"][0]["degenerate"]["valid"] == 1
    assert meta["attempts"][0]["degenerate"]["count"] == 2
    assert not (full / "MVI_00002").exists() and not (full / "seal.json").exists()
    assert (full / ".MVI_00002.partial" / "degenerate.jsonl").exists()

    # Corrupting degenerate.jsonl in published MVI_00001 blocks resume.
    degen_path = full / "MVI_00001" / "degenerate.jsonl"
    saved_bytes = degen_path.read_bytes()
    degen_path.write_bytes(b"{}\n")
    with pytest.raises(ValueError):
        collect(run_env.m1, run_env.run, "full", worker)
    degen_path.write_bytes(saved_bytes)

    # Resume restarts MVI_00002 from frame 1 without double-counting the discarded partial detection.
    calls.clear()
    worker.detector.detect = lambda token: calls.append(token) or (
        [BUS_VALID, degen_low] if token == "MVI_00002:5" else []
    )
    data = collect(run_env.m1, run_env.run, "full", worker)
    assert calls == [f"MVI_00002:{i}" for i in range(1, 51)]
    assert data == sealed(full)
    assert data["attempts"][0]["degenerate"]["valid"] == 1
    assert data["attempts"][0]["degenerate"]["count"] == 2
    assert data["degenerate"]["valid"] == 2
    assert data["degenerate"]["count"] == 2
    assert data["degenerate"]["total_saved"] == 4
    assert data["degenerate"]["by_label"] == {
        "car": 1,
        "motorcycle": 0,
        "bus": 0,
        "truck": 1,
    }
    assert data["degenerate"]["by_confidence_band"] == {
        "<0.01": 1,
        "[0.01,0.1)": 1,
        "[0.1,0.4)": 0,
        "[0.4,1]": 0,
    }
    assert data["degenerate"]["rate"] == 0.5
    assert data["degenerate"]["rate_by_label"]["car"] == 0.25
    assert data["degenerate"]["rate_by_confidence_band"]["<0.01"] == 0.25
    assert verify_collection(run_env.run, "full")[0] == data

    # Tampering with metadata["degenerate"] alone (even with matching seal.json) is caught.
    meta_path = full / "metadata.json"
    tampered = load_json(meta_path)
    tampered["degenerate"]["count"] = 0
    meta_path.write_bytes(line(tampered))
    (full / "seal.json").write_bytes(line({"metadata_sha256": digest(meta_path)}))
    with pytest.raises(ValueError, match="degenerate summary mismatch"):
        verify_collection(run_env.run, "full")

    # Corrupting degenerate.jsonl on a sealed run also blocks resume.
    degen_path.write_bytes(b"")
    with pytest.raises(ValueError):
        collect(run_env.m1, run_env.run, "full", worker)


def test_confidence_band_boundaries_and_stop_at_exact_0_4(run_env, worker):
    just_below_001 = math.nextafter(0.01, 0.0)
    just_below_01 = math.nextafter(0.1, 0.0)
    just_below_04 = math.nextafter(0.4, 0.0)
    assert [
        confidence_band(v)
        for v in (
            0.0,
            just_below_001,
            0.01,
            just_below_01,
            0.1,
            just_below_04,
            0.4,
            1.0,
        )
    ] == [
        "<0.01",
        "<0.01",
        "[0.01,0.1)",
        "[0.01,0.1)",
        "[0.1,0.4)",
        "[0.1,0.4)",
        "[0.4,1]",
        "[0.4,1]",
    ]
    assert list(CONFIDENCE_BANDS) == ["<0.01", "[0.01,0.1)", "[0.1,0.4)", "[0.4,1]"]

    below = DegenerateDetection(
        "car", 2, just_below_04, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
    )
    exact = DegenerateDetection(
        "bus", 5, 0.4, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
    )
    seen = []

    def detect(token):
        seen.append(token)
        if token == "MVI_00001:1":
            return [CAR_VALID, below]
        if token == "MVI_00002:2":
            return [CAR_VALID, exact, BUS_VALID]
        return []

    worker.detector.detect = detect
    with pytest.raises(DegenerateStopError) as exc_info:
        collect(run_env.m1, run_env.run, "full", worker)
    assert exc_info.value.reason == "degenerate_confidence_gte_0.4"
    assert seen[-1] == "MVI_00002:2" and "MVI_00002:3" not in seen

    full = run_env.run / "full"
    meta = load_json(full / "metadata.json")
    assert meta["status"] == "interrupted"
    assert (full / "MVI_00001").is_dir()
    assert not (full / "MVI_00002").exists() and not (full / "seal.json").exists()
    assert meta["attempts"][0]["stop_reason"] == "degenerate_confidence_gte_0.4"
    assert meta["degenerate"]["valid"] == 2
    assert meta["degenerate"]["count"] == 2
    assert meta["degenerate"]["by_confidence_band"] == {
        "<0.01": 0,
        "[0.01,0.1)": 0,
        "[0.1,0.4)": 1,
        "[0.4,1]": 1,
    }
    assert meta["degenerate"]["rate"] == 0.5
    assert meta["degenerate"]["stop_reason"] == "degenerate_confidence_gte_0.4"


def test_rate_threshold_exact_boundaries_and_within_frame_crossing(layout):
    frame = layout[0]
    low = DegenerateDetection(
        "car", 2, 0.05, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
    )

    # 100% degenerate before 50,000 saved never stops (all confidence < 0.4).
    before_50k = DegenerateTracker()
    before_50k.count = 49_998
    before_50k.by_label["car"] = 49_998
    before_50k.by_confidence_band["[0.01,0.1)"] = 49_998
    before_50k.observe(frame, 1, low)
    assert before_50k.count == 49_999 and before_50k.valid == 0

    # Exact 500 / 50,000 == 1.0% continues; next degenerate crosses >1% even if valid boxes follow in-frame.
    crossing_degen = DegenerateTracker()
    crossing_degen.valid = 49_500
    crossing_degen.count = 499
    crossing_degen.by_label["car"] = 499
    crossing_degen.by_confidence_band["[0.01,0.1)"] = 499
    crossing_degen.observe(frame, 1, low)
    assert crossing_degen.snapshot()["total_saved"] == 50_000
    assert crossing_degen.snapshot()["rate"] == 0.01
    with pytest.raises(DegenerateStopError) as exc_info:
        for pos, box in enumerate([low] + [CAR_VALID] * 100, 1):
            crossing_degen.observe(frame, pos, box)
    assert exc_info.value.reason == "degenerate_rate_gt_0.01"
    assert exc_info.value.summary["count"] == 501
    assert exc_info.value.summary["total_saved"] == 50_001

    # Valid detection pushing total_saved from 49,999 to 50,000 when count=501 also stops immediately.
    crossing_valid = DegenerateTracker()
    crossing_valid.valid = 49_498
    crossing_valid.count = 501
    crossing_valid.by_label["car"] = 501
    crossing_valid.by_confidence_band["[0.01,0.1)"] = 501
    with pytest.raises(DegenerateStopError) as exc_info:
        crossing_valid.observe(frame, 1, CAR_VALID)
    assert exc_info.value.reason == "degenerate_rate_gt_0.01"
    assert exc_info.value.summary["total_saved"] == 50_000
    assert exc_info.value.summary["count"] == 501


def test_collect_rate_stop_across_sequences_with_real_50k_threshold(
    tmp_path, monkeypatch, worker
):
    for name in list(SEQUENCES):
        monkeypatch.delitem(SEQUENCES, name)
    monkeypatch.setitem(SEQUENCES, "MVI_00001", (1, 166))  # 166 * 300 = 49,800 saved
    monkeypatch.setitem(SEQUENCES, "MVI_00002", (2, 50))
    env = _setup_run(expected_frames(), tmp_path)
    low = DegenerateDetection(
        "car", 2, 0.05, 10.0, 10.0, 10.0, 20.0, "nonpositive_clipped_width"
    )
    valid_frame = [CAR_VALID] * MAX_DET
    degen_200 = [low] * 200 + [CAR_VALID] * 100
    degen_300 = [low] * MAX_DET
    degen_1 = [low] + [CAR_VALID] * 299

    def detect(token):
        seq, num = token.split(":")
        num = int(num)
        if seq == "MVI_00001":
            if num == 1:
                return degen_300
            if num == 2:
                return degen_200
            return valid_frame
        if num == 1:
            return degen_1
        pytest.fail("advanced past rate stop")

    worker.detector.detect = detect
    with pytest.raises(DegenerateStopError) as exc_info:
        collect(env.m1, env.run, "full", worker)
    assert exc_info.value.reason == "degenerate_rate_gt_0.01"
    full = env.run / "full"
    meta = load_json(full / "metadata.json")
    assert meta["status"] == "interrupted"
    assert (full / "MVI_00001").is_dir()
    assert not (full / "MVI_00002").exists() and not (full / "seal.json").exists()
    assert meta["degenerate"]["valid"] == 49_499
    assert meta["degenerate"]["count"] == 501
    assert meta["degenerate"]["total_saved"] == 50_000
    assert meta["degenerate"]["rate"] == 501 / 50_000
    assert meta["degenerate"]["stop_reason"] == "degenerate_rate_gt_0.01"


def test_disk_space_bound_covers_worst_case_degenerate_and_ledger(
    run_env, worker, monkeypatch
):
    frames = run_env.frames[:50]
    worst_degen = dict(
        sequence=frames[-1].sequence,
        frame_num=frames[-1].frame_num,
        position=MAX_DET,
        label="motorcycle",
        coco_id=7,
        confidence=1.7976931348623157e308,
        x1=-1.7976931348623157e308,
        y1=-1.7976931348623157e308,
        x2=-1.7976931348623157e308,
        y2=-1.7976931348623157e308,
        reason=max(DEGENERATE_REASONS, key=len),
    )
    worst_ledger = dict(
        sequence=frames[0].sequence,
        frame_num=frames[-1].frame_num,
        success=True,
        count=MAX_DET,
        offset=len(frames) * MAX_DET,
        degenerate_count=MAX_DET,
        degenerate_offset=len(frames) * MAX_DET,
    )
    needed = len(frames) * (MAX_DET * len(line(worst_degen)) + len(line(worst_ledger)))
    nonfinite_degen = DegenerateDetection(
        "motorcycle",
        3,
        0.12345678901234567,
        math.copysign(math.nan, -1.0),
        -math.inf,
        math.inf,
        math.nan,
        "nonfinite_coordinates",
    ).record(frames[-1], MAX_DET)
    assert len(line(nonfinite_degen)) < len(line(worst_degen))

    monkeypatch.setattr(
        "m3.workers.shutil.disk_usage", lambda folder: SimpleNamespace(free=needed - 1)
    )
    with pytest.raises(OSError, match="insufficient disk"):
        _check_space(run_env.run, frames)
    monkeypatch.setattr(
        "m3.workers.shutil.disk_usage", lambda folder: SimpleNamespace(free=needed)
    )
    _check_space(run_env.run, frames)

    monkeypatch.setattr(
        "m3.workers.shutil.disk_usage", lambda folder: SimpleNamespace(free=needed - 1)
    )
    worker.decode = lambda path: pytest.fail(
        "decoded frame with insufficient disk space"
    )
    with pytest.raises(OSError, match="insufficient disk"):
        collect(run_env.m1, run_env.run, "full", worker)
    assert not (run_env.run / "full" / "seal.json").exists()
