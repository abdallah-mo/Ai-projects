import pytest

from m3 import scoring
from m3.metadata import load_json
from m3.storage import Prediction
from m3.workers import collect


def predictions(token):
    if token == "MVI_00001:1":
        # First car and GT each exactly half ignored; the second car is fully ignored.
        return [
            Prediction("car", 0.4, 0.0, 0.0, 10.0, 10.0),
            Prediction("car", 0.4, 0.0, 0.0, 5.0, 5.0),
        ]
    if token == "MVI_00002:1":
        # Equal-score FP before TP: AP=1/2. Both below the operating point.
        return [
            Prediction("bus", 0.2, 40.0, 0.0, 50.0, 10.0),
            Prediction("bus", 0.2, 0.0, 0.0, 10.0, 10.0),
            Prediction("truck", 0.4, 10.0, 0.0, 20.0, 10.0),
            Prediction("motorcycle", 0.9, 20.0, 0.0, 30.0, 10.0),
        ]
    return []


def test_real_m2_four_variants_on_synthetic_sealed_inputs(
    prepared, worker, monkeypatch
):
    c = prepared
    worker.detector.detect = predictions
    collect(c.m1, c.run, "full", worker)
    calls = []
    original = scoring.evaluate

    def record(data, detections, **kwargs):
        calls.append((id(detections), kwargs))
        return original(data, detections, **kwargs)

    monkeypatch.setattr(scoring, "evaluate", record)
    result = scoring.score(c.run, c.manifest, c.xml, resources=worker.resources)
    assert len({call[0] for call in calls}) == 1
    assert [call[1] for call in calls] == [
        dict(
            ignore_policy="project_ignore_v1",
            threshold=0.5,
            inclusive=True,
            apply_to_gt=True,
        ),
        dict(
            ignore_policy="project_ignore_v1",
            threshold=0.5,
            inclusive=False,
            apply_to_gt=True,
        ),
        dict(
            ignore_policy="project_ignore_v1",
            threshold=0.5,
            inclusive=True,
            apply_to_gt=False,
        ),
        dict(ignore_policy="off"),
    ]
    variants = result["variants"]
    primary = variants["primary"]
    assert primary["ignored_detections"] == 2
    assert primary["classes"]["car"]["ap50"] is None
    assert primary["map50"] is None
    assert variants["strict_boundary"]["classes"]["car"]["operating"]["tp"] == 1
    assert variants["strict_boundary"]["ignored_detections"] == 1
    assert variants["detections_only"]["classes"]["car"]["operating"]["fn"] == 1
    assert variants["off"]["classes"]["car"]["operating"]["fp"] == 1
    assert variants["off"]["map50_95"] == 0.75
    for report in variants.values():
        assert report["frames"] == 100 and "unverified" in report["disclosure"]
        assert report["classes"]["bus"]["ap50_95"] == 0.5
        assert report["classes"]["bus"]["operating"]["recall"] == 0
        assert report["coverage"]["van"]["truck"] == 1
        assert report["coverage"]["van"]["fraction"] == 1.0
        assert report["coverage"]["others"]["not_detected"] == 1
    saved = load_json(c.run / "scores" / "results.json")
    assert saved["variants"]["primary"]["classes"]["car"]["ap50"] is None


@pytest.mark.parametrize("invalid", ["pilot", "unsealed", "extra", "corrupt"])
def test_scoring_rejects_invalid_runs_before_join(
    prepared, worker, invalid, monkeypatch
):
    c = prepared
    collect(c.m1, c.run, "pilot" if invalid == "pilot" else "full", worker)
    if invalid == "unsealed":
        (c.run / "full" / "seal.json").unlink()
    elif invalid == "extra":
        (c.run / "full" / "unexpected").mkdir()
    elif invalid == "corrupt":
        (c.run / "full" / "MVI_00002" / "frames.jsonl").write_bytes(b"")
    monkeypatch.setattr(
        scoring, "load_dataset", lambda *a, **k: pytest.fail("premature join")
    )
    with pytest.raises((FileNotFoundError, ValueError)):
        scoring.score(c.run, c.manifest, c.xml, resources=worker.resources)
    assert not (c.run / "scores").exists()


def test_manifest_and_xml_are_checked_again_at_scoring(prepared, worker):
    c = prepared
    collect(c.m1, c.run, "full", worker)
    xml = c.xml / "MVI_00001.xml"
    xml.write_bytes(xml.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="XML SHA-256"):
        scoring.score(c.run, c.manifest, c.xml, resources=worker.resources)
    c.manifest.write_bytes(c.manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        scoring.score(c.run, c.manifest, c.xml, resources=worker.resources)


def test_changed_detections_during_join_stop_before_evaluate(
    prepared, worker, monkeypatch
):
    c = prepared
    worker.detector.detect = predictions
    collect(c.m1, c.run, "full", worker)
    original = scoring.load_dataset

    def change_after_verification(*args, **kwargs):
        data = original(*args, **kwargs)
        path = c.run / "full" / "MVI_00001" / "detections.jsonl"
        path.write_bytes(
            path.read_bytes().replace(b'"confidence":0.4', b'"confidence":0.5')
        )
        return data

    monkeypatch.setattr(scoring, "load_dataset", change_after_verification)
    monkeypatch.setattr(
        scoring, "evaluate", lambda *a, **k: pytest.fail("scored changed predictions")
    )
    with pytest.raises(ValueError, match="changed during join"):
        scoring.score(c.run, c.manifest, c.xml, resources=worker.resources)
