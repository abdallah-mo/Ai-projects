from types import SimpleNamespace

import pytest

from m3.metadata import load_json
from m3.timing import combine, measure, run_repeat, statistics_ms, summarize


def test_nearest_rank_and_median_fps():
    # 20 observations: rank 19, not the maximum or an interpolated value.
    assert statistics_ms(range(20, 0, -1), fps=True) == {
        "n": 20,
        "mean_ms": 10.5,
        "median_ms": 10.5,
        "p95_ms": 19,
        "fps": 1000 / 10.5,
    }
    assert statistics_ms(range(1, 22))["p95_ms"] == 20
    assert statistics_ms(range(1, 201))["p95_ms"] == 190
    assert statistics_ms([2, 4, 100], fps=True)["fps"] == 250
    assert statistics_ms([0], fps=True)["fps"] is None


@pytest.mark.parametrize("values", [[], [-1], [float("nan")], [float("inf")]])
def test_invalid_clock_samples(values):
    with pytest.raises(ValueError):
        statistics_ms(values)


def test_warmup_exclusion_wall_boundaries_and_speed_copy(corpus, worker):
    calls = []
    shared = {}
    worker.detector.model = SimpleNamespace(predictor=SimpleNamespace(speed=shared))

    def detect(token):
        calls.append(token)
        shared.update(preprocess=0.1, inference=len(calls) / 10, postprocess=0.2)
        return []

    worker.detector.detect = detect
    # Only two timed calls consume clock ticks. Decodes: 1,3; detector: 4,6.
    ticks = iter([0, 1, 5, 20, 23, 29])
    records = measure(
        corpus.m1,
        worker,
        corpus.frames[:20],
        corpus.frames[20:22],
        clock=lambda: next(ticks) * 1_000_000,
    )
    shared.clear()
    assert len(calls) == 22
    assert [r["frame_num"] for r in records] == [21, 22]
    assert [r["inference"] for r in records] == [2.1, 2.2]
    assert [r["decode"] for r in records] == [1, 3]
    assert [r["detector"] for r in records] == [4, 6]
    assert [r["end_to_end"] for r in records] == [5, 9]
    summary = summarize(records)
    assert summary["detector"]["fps"] == 200
    assert summary["end_to_end"]["fps"] == 1000 / 7
    assert summary["preprocess"]["median_ms"] == 0.1
    assert summary["postprocess"]["median_ms"] == 0.2


def test_missing_speed_is_flagged_and_never_fabricated(corpus, worker):
    ticks = iter([0, 1_000_000, 5_000_000])
    records = measure(
        corpus.m1, worker, (), corpus.frames[:1], clock=lambda: next(ticks)
    )
    assert len(worker.warnings) == 3
    assert records[0]["inference"] is None
    assert summarize(records)["postprocess"] is None
    assert summarize(records)["detector"]["median_ms"] == 4


def test_timing_repeat_outputs_and_aggregation(prepared, worker):
    c = prepared
    medians = []
    for i in (1, 2, 3):
        worker.warnings = []
        data = run_repeat(c.m1, c.run, worker, i)
        assert data["warmup_frames"] == 20 and data["timed_frames"] == 50
        assert data["config"]["requested"]["conf"] == 0.4
        assert data["config"]["inputs_sha256"].keys() == {"warmup", "sample"}
        medians.append(data["summary"]["detector"]["median_ms"])
    assert not list(c.run.rglob("detections.jsonl"))
    report = combine(c.run)
    assert report["median_ranges_ms"]["detector"] == [min(medians), max(medians)]
    assert load_json(c.run / "timing" / "summary.json") == report
    (c.run / "timing" / "2" / "milliseconds.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="hash"):
        combine(c.run)
