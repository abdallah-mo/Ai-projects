"""Exercise the portable timing loop with tokens, synthetic clocks and fake child replies."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import m3_lite_timing as lite


def test_exact_schedule_and_clock_boundaries(monkeypatch, worker):
    plan = lite.paths.split(lite.paths.expected_frames())
    events = []
    now = 0

    def advance(ms):
        nonlocal now
        now += ms * 1_000_000

    def local(frame, root):
        advance(2)
        return frame.key

    def detect(key):
        events.append(key)
        advance(100 if len(events) <= 20 else 5)
        return []

    monkeypatch.setattr(lite.paths.Frame, "local", local)
    worker.decode = lambda key: advance(1) or key
    worker.detector.detect = detect
    worker.detector.model = SimpleNamespace(
        predictor=SimpleNamespace(
            speed=dict(preprocess=0.5, inference=4.0, postprocess=0.5)
        )
    )
    worker.resources = lambda: advance(3)
    result = lite.measure(None, worker, clock=lambda: now)
    assert events == [f.key for f in plan["warmup"] + plan["sample"]]
    assert result["frames"] == 200 and result["warmup"] == 20
    assert result["summary"]["detector"]["fps"] == 200
    assert result["summary"]["end_to_end"]["median_ms"] == 6
    # Include path resolution for all timed calls, plus 199 between-frame checks.
    assert result["loop_ns"] == (200 * 8 + 199 * 3) * 1_000_000
    assert result["actual_fps"] == pytest.approx(200 / 2.197)


def test_missing_stage_stops_in_warmup(worker, monkeypatch):
    monkeypatch.setattr(lite.paths.Frame, "local", lambda f, root: f.key)
    worker.decode = lambda key: key
    with pytest.raises(ValueError, match="stage missing"):
        lite.measure(None, worker, clock=lambda: 0)


def test_explicit_consent_and_weights_required(monkeypatch, tmp_path):
    monkeypatch.setattr(
        lite.subprocess, "run", lambda *a, **kw: pytest.fail("worker started")
    )
    weights = tmp_path / "yolov8n.pt"
    weights.write_bytes(b"token")
    monkeypatch.setattr(
        sys, "argv", ["timing", "--weights", str(weights), "--m1", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as exc:
        lite.main()
    assert exc.value.code == 2
    with pytest.raises(ValueError, match="SHA-256"):
        lite.series(tmp_path, weights)


def test_child_bootstrap_with_stubs(tmp_path):
    # No site packages, model, images or real clock. Check cwd and JSON framing.
    script = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
import m3_lite_timing as lite
def build(weights):
    print("setup log")
    assert weights.name == "weights.token"
    assert Path.cwd() == Path(os.environ["YOLO_CONFIG_DIR"])
    assert os.environ["YOLO_OFFLINE"] == "true"
    assert "torch" not in sys.modules and "ultralytics" not in sys.modules
    return "stub"
lite._build = build
lite.measure = lambda m1, worker: dict(worker=worker, dataset=m1.name)
lite._child()
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            script,
            str(lite.PROJECT),
            "data",
            "weights.token",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == {"worker": "stub", "dataset": "data"}
    assert b"setup log" in result.stderr


@pytest.mark.parametrize("fault", [None, "profile", "count", "timeout"])
def test_sequential_process_requests_and_combined_rate(tmp_path, monkeypatch, fault):
    weights = tmp_path / "yolov8n.pt"
    weights.write_bytes(b"synthetic")
    monkeypatch.setattr(lite, "WEIGHTS", lite.digest(weights))
    caches = []

    def run(command, *, cwd, check, timeout, stdout):
        assert command[:3] == [sys.executable, "-B", "-c"]
        assert command[-3:-1] == [str(tmp_path), str(weights)]
        assert cwd == lite.PROJECT and check and timeout == 600
        assert all(not p.exists() for p in caches)
        cache = Path(command[-1])
        assert cache.is_dir()
        caches.append(cache)
        n = len(caches)
        if n == 2 and fault == "timeout":
            raise lite.subprocess.TimeoutExpired(command, timeout)
        result = dict(
            profile=n if fault == "profile" else 1,
            environment={},
            warmup=20,
            frames=199 if fault == "count" and n == 2 else 200,
            loop_ns=n * 10**9,
            summary={"detector": {"n": 200}},
        )
        return SimpleNamespace(stdout=json.dumps(result))

    monkeypatch.setattr(lite.subprocess, "run", run)
    if fault:
        error = lite.subprocess.TimeoutExpired if fault == "timeout" else ValueError
        with pytest.raises(error):
            lite.series(tmp_path, weights)
        assert len(caches) == 2
    else:
        result = lite.series(tmp_path, weights)
        assert result["actual_fps"] == 100
        assert [r["repeat"] for r in result["repeats"]] == [1, 2, 3]
        assert len(set(caches)) == 3
    assert all(not p.exists() for p in caches)
