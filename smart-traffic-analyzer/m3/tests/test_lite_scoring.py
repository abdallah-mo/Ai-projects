"""Differential tests against the unmodified M2 oracle and failure gates."""

import json
import math
import random
import sys
from types import SimpleNamespace

import pytest

import m3_lite_scoring as lite
from evaluation.evaluator import evaluate
from evaluation.geometry import Box
from evaluation.models import PREDICTIONS, XML_CLASSES, Dataset, Detection, GroundTruth
from evaluation.tests.examples import K2, OTHER, A, B, C, D, E, K, gt, pred
from m3.metadata import digest, line
from m3.scoring import _report
from m3.storage import DegenerateDetection, Prediction
from m3.workers import collect

OPTIONS = {
    "primary": dict(
        ignore_policy="project_ignore_v1", inclusive=True, apply_to_gt=True
    ),
    "strict_boundary": dict(
        ignore_policy="project_ignore_v1", inclusive=False, apply_to_gt=True
    ),
    "detections_only": dict(
        ignore_policy="project_ignore_v1", inclusive=True, apply_to_gt=False
    ),
    "off": dict(ignore_policy="off"),
}


def compare(data, detections):
    frames = [
        (key, [d for d in detections if d.frame == key]) for key in sorted(data.frames)
    ]
    results = lite._evaluate(data, iter(frames), lambda: None)
    assert list(results) == list(OPTIONS)
    for name, options in OPTIONS.items():
        expected = evaluate(data, detections, **options)
        assert results[name] == expected
        assert line(_report(results[name])) == line(_report(expected))
    return results


def test_global_ties_duplicates_adjacent_floats_and_zero_return_frame():
    data = Dataset(frozenset([K, K2, OTHER]), (gt(key=OTHER), gt(B, "bus", 2, OTHER)))
    bottom = math.nextafter(0.4, 0)
    top = math.nextafter(0.4, 1)
    result = compare(
        data,
        [
            pred(B, 0.4),
            pred(B, 0.4),
            pred(A, 0.4, "bus"),
            pred(A, 0.4, key=OTHER),
            pred(A, 0.4, key=OTHER),
            pred(B, bottom, "bus", OTHER),
            pred(B, top, "bus", OTHER),
        ],
    )["off"]
    assert result.classes["car"].ap50 == 1 / 3
    assert result.classes["car"].operating.fp == 3
    assert result.classes["bus"].ap50 == 1 and result.classes["bus"].operating.fp == 1


def test_assignment_ties_and_fresh_thresholds():
    # First prediction covers both targets at .50. ID 1 wins even though last.
    right = Box(10, 0, 20, 10)
    both = Box(0, 0, 20, 10)
    data = Dataset(frozenset([K]), (gt(A, tid=2), gt(right, tid=1)))
    result = compare(data, [pred(both, 0.9), pred(A, 0.9)])["off"].classes["car"]
    assert result.operating.tp == 2 and result.ap50 == 1
    assert result.ap_by_iou[0.55] == 0.5 * 51 / 101


def test_repeated_object_is_two_occurrences():
    data = Dataset(frozenset([K]), (gt(),))
    repeated = pred()
    result = compare(data, [repeated, repeated])["off"].classes["car"]
    assert result.operating.tp == result.operating.fp == 1


def test_all_iou_boundaries_and_more_tps_than_recall_samples():
    keys = [("sequence", i) for i in range(1, 138)]
    data = Dataset(frozenset(keys), tuple(gt(key=k) for k in keys))
    detections = []
    for i, key in enumerate(keys):
        # Exact areas 50, 55, ..., 95 against 100. Interleave higher-ranked FPs.
        if i % 3:
            detections.append(pred(B, 0.7, key=key))
        detections.append(pred(Box(0, 0, 5 + (i % 10) / 2, 10), 0.7, key=key))
    car = compare(data, detections)["off"].classes["car"]
    assert car.operating.tp == 137 and len(set(car.ap_by_iou.values())) == 10


def test_clipped_union_boundaries_replay_and_diagnostics():
    clipped = Box(-1, 0, 10, 10)
    regions = (Box(-1, 0, 3, 10), Box(2, 0, 5, 10))
    data = Dataset(
        frozenset([K, OTHER]),
        (
            gt(clipped),
            gt(B, "van", 2),
            gt(B, "others", 3),
            gt(key=OTHER),
        ),
        {"S1": regions, "S2": (Box(0, 0, 4, 10),)},
    )
    results = compare(
        data,
        [
            pred(clipped, 0.4),
            pred(B, 0.99, "motorcycle"),
            pred(B, 0.4, "truck"),
            pred(B, 0.4),
            pred(B, 0.4, "bus"),
            pred(D, 0.3, key=OTHER),
            pred(D, 0.3, key=OTHER),
            pred(A, 0.2, key=OTHER),
        ],
    )
    primary = results["primary"]
    assert primary.ignored_detections_would_match == 1
    assert results["detections_only"].ignored_detections_would_match == 2
    assert results["strict_boundary"].ignored_detections == 2
    assert primary.coverage["van"].truck == primary.coverage["others"].truck == 1
    assert primary.unmatched_overlapping_van_or_others == 2
    assert (
        primary.clipped_regions
        == primary.clipped_targets
        == primary.clipped_detections
        == 1
    )


@pytest.mark.parametrize(
    "targets,detections",
    [
        ([], []),
        ([gt()], []),
        ([], [pred(), pred(label="truck")]),
        ([gt()], [pred(score=0.001)]),
        ([gt()], [pred()]),
    ],
)
def test_undefined_metrics_and_warnings(targets, detections):
    compare(Dataset(frozenset([K]), tuple(targets), {"S1": (A,)}), detections)


@pytest.mark.parametrize("seed", range(6))
def test_seeded_multisequence_equivalence(seed):
    rng = random.Random(seed)
    keys = [(seq, index) for seq in ("a", "b") for index in range(1, 19)]
    boxes = (A, B, C, D, E, Box(2.75, 0, 11.125, 10), Box(-1.5, 0, 7.5, 11))
    targets, detections = [], []
    for key in keys:
        for tid in range(20):
            targets.append(
                GroundTruth(key, tid, rng.choice(XML_CLASSES), rng.choice(boxes))
            )
        for _ in range(rng.randrange(30)):
            score = rng.choice((0.001, 0.4, 0.7, 1.0, rng.random()))
            detections.append(
                Detection(key, rng.choice(PREDICTIONS), score, rng.choice(boxes))
            )
    data = Dataset(
        frozenset(keys), tuple(targets), {"a": (D, C), "b": (Box(2, 0, 6, 10),)}
    )
    compare(data, detections)


def test_sealed_stream_cli_and_tampering(prepared, worker, monkeypatch, capsys):
    c = prepared
    good = Prediction("car", 0.4, 0.0, 0.0, 10.0, 10.0)
    bad = DegenerateDetection(
        "car", 2, 0.005, 1.0, 540.0, 2.0, 540.0, "nonpositive_clipped_height"
    )
    worker.detector.detect = lambda token: (
        [good, bad] + [good] * 298 if token == "MVI_00001:1" else []
    )
    collect(c.m1, c.run, "full", worker)
    monkeypatch.setattr(lite, "_check_memory", lambda: None)
    pin = digest(c.run / "full/metadata.json")
    before = {p: digest(p) for p in c.run.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--collection",
            str(c.run),
            "--manifest",
            str(c.manifest),
            "--xml-dir",
            str(c.xml),
            "--metadata-sha256",
            pin,
        ],
    )
    lite.main()
    report = json.loads(capsys.readouterr().out)
    assert before == {p: digest(p) for p in c.run.rglob("*") if p.is_file()}
    assert report["frames_at_cap"] == report["degenerate"]["count"] == 1
    assert report["strict_protocol_compliance"] is False
    data = lite.load_dataset(c.manifest, c.xml)
    records = [Detection(c.frames[0].key, "car", 0.4, A)] * 299
    for name, options in OPTIONS.items():
        variant = report["variants"][name]
        expected = evaluate(data, records, **options)
        kept = name in {"strict_boundary", "off"}
        assert variant.pop("pooled_precision") == (1 / 299 if kept else None)
        support = sum(v.support for v in expected.classes.values())
        assert variant.pop("pooled_recall") == (1 / support if kept else 0)
        assert variant == json.loads(line(_report(expected)))

    def run():
        return lite.score(c.run, c.manifest, c.xml, metadata_sha256=pin)

    with pytest.raises(ValueError, match="SHA-256"):
        lite.score(c.run, c.manifest, c.xml, metadata_sha256="0" * 64)
    original = lite._evaluate

    def change_after_join(*args):
        result = original(*args)
        (c.run / "full/MVI_00001/detections.jsonl").write_bytes(b"")
        return result

    monkeypatch.setattr(lite, "_evaluate", change_after_join)
    with pytest.raises(ValueError, match="hash mismatch"):
        run()
    monkeypatch.setattr(
        lite, "load_dataset", lambda *a, **kw: pytest.fail("premature XML read")
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        run()


def test_peak_budget_is_decimal_and_inclusive(monkeypatch):
    info = SimpleNamespace(peak_wset=750_000_000, rss=1)
    memory = SimpleNamespace(total=8_000_000_001, available=1)
    monkeypatch.setattr(
        lite.psutil, "Process", lambda: SimpleNamespace(memory_info=lambda: info)
    )
    monkeypatch.setattr(lite.psutil, "virtual_memory", lambda: memory)
    lite._check_memory()
    info.peak_wset += 1
    with pytest.raises(MemoryError):
        lite._check_memory()
    info.peak_wset -= 1
    memory.available = 0
    with pytest.raises(MemoryError):
        lite._check_memory()
