"""Public replay tests use only generated inputs, including the rank payload."""

import json
import struct
from hashlib import sha256
from types import SimpleNamespace

import pytest

from m3 import replay


def save(path, data):
    raw = data if isinstance(data, bytes) else json.dumps(data).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def test_plan():
    assert {k: v["frames"] for k, v in replay.plan().items()} == {
        "full": 10790,
        "sample": 200,
        "warmup": 20,
    }


def test_interpolation():
    assert replay.average_precision([], 1) == 0
    assert replay.average_precision([0], 2) == 51 / 101
    assert replay.average_precision([1, 2], 2) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="unordered"):
        replay.average_precision([2, 2], 2)


def test_score_replay_and_tampering(tmp_path, monkeypatch):
    index, variants = [], {}
    for policy in replay.POLICIES:
        classes = {}
        for label in ("car", "bus"):
            values = {}
            for n in range(50, 96, 5):
                index.append(
                    dict(
                        label=label,
                        threshold=n / 100,
                        support=1,
                        operating=2,
                        offset=4 * len(index),
                        size=4,
                    )
                )
                values[str(n / 100)] = 0.5
            classes[label] = dict(
                support=1,
                ap_by_iou=values,
                ap50=0.5,
                ap50_95=0.5,
                operating=dict(tp=1, fp=1, fn=0, precision=0.5, recall=1),
            )
        variants[policy] = dict(classes=classes, map50=0.5, map50_95=0.5)
    payload = tmp_path / "scores/tp_positions.u32"
    hashes = {
        "scores/results.json": save(
            tmp_path / "scores/results.json", dict(variants=variants, frames_at_cap=0)
        ),
        "scores/rank_index.json": save(tmp_path / "scores/rank_index.json", index),
        "scores/tp_positions.u32": save(payload, struct.pack("<I", 1) * 80),
    }
    monkeypatch.setattr(
        replay, "SCORE_SEAL", save(tmp_path / "seal.json", dict(sha256=hashes))
    )
    result = replay.scores(tmp_path)
    assert result["variants"]["primary"]["precision"] == 0.5
    assert result["variants"]["off"]["recall"] == 1
    payload.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        replay.scores(tmp_path)


def test_timing_replay_with_windows_keys(tmp_path, monkeypatch):
    sample = [SimpleNamespace(key=("A", n)) for n in (1, 2, 3)]
    monkeypatch.setattr(replay.paths, "split", lambda _: {"sample": sample})
    rows = [
        dict(
            sequence="A",
            frame_num=n,
            decode=1,
            detector=ms,
            end_to_end=1 + ms,
            preprocess=None,
            inference=None,
            postprocess=None,
        )
        for n, ms in enumerate([1, 1, 5], 1)
    ]
    summary, rate = replay.repeat(rows, sample, 15_000_000)
    assert rate == 200
    assert summary["end_to_end"]["fps"] == 500
    with pytest.raises(ValueError, match="frame order"):
        replay.repeat(rows[::-1], sample, 15_000_000)
    with pytest.raises(ValueError, match="loop duration"):
        replay.repeat(rows, sample, 1)
    hashes, results = {}, []
    for i in (1, 2, 3):
        key = f"timing/{i}/milliseconds.jsonl"
        hashes[key.replace("/", "\\")] = save(
            tmp_path / key, b"\n".join(json.dumps(r).encode() for r in rows)
        )
        receipt = save(
            tmp_path / f"runtime-{i}/receipt.json",
            dict(loop_ns=15_000_000, ordered_opens=220),
        )
        results.append(
            dict(
                repeat=i,
                summary=summary,
                actual_fps=rate,
                receipt_sha256=receipt,
                process_peak=1,
                system_peak=2,
            )
        )
    record = tmp_path / "verified.json"
    monkeypatch.setattr(
        replay, "TIMING_RECORD", save(record, dict(hashes=hashes, results=results))
    )
    assert replay.timings(record, tmp_path)["actual_fps"] == 200
    (tmp_path / "runtime-2/receipt.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256"):
        replay.timings(record, tmp_path)
