"""No model or image library is needed, including during test collection."""

import csv
import sys
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace

import pytest


class NoModelImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "ultralytics",
            "torch",
            "torchvision",
            "src",
            "cv2",
        }:
            raise AssertionError(f"model or image dependency imported: {fullname}")


@contextmanager
def no_model_imports():
    guard = NoModelImports()
    sys.meta_path.insert(0, guard)
    try:
        yield
    finally:
        sys.meta_path.remove(guard)


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    # Scope the guard to this subtree; application geometry tests import cv2.
    with no_model_imports():
        return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    with no_model_imports():
        return (yield)


@pytest.fixture
def layout(monkeypatch):
    from m3.paths import SEQUENCES, expected_frames

    for name in list(SEQUENCES):
        monkeypatch.delitem(SEQUENCES, name)
    for i in (1, 2):
        monkeypatch.setitem(SEQUENCES, f"MVI_{i:05d}", (i, 50))
    return expected_frames()


@pytest.fixture
def corpus(layout, tmp_path, monkeypatch):
    """Plain text tokens stand in for images; no JPEG bytes or decoder."""
    from evaluation.loader import FIELDS
    from m3 import prepare
    from m3.workers import groups

    dataset = tmp_path / "dataset"
    m1 = dataset / "m1"
    xml_dir = dataset / "annotations"
    xml_dir.mkdir(parents=True)
    (xml_dir / "annotations.zip").write_bytes(b"forbidden archive token")
    manifest = m1 / "artifacts" / "m1_manifest.csv"
    manifest.parent.mkdir(parents=True)
    rows = []
    for seq, frames in groups(layout).items():
        root = ET.Element("sequence", name=seq)
        region = ET.SubElement(root, "ignored_region")
        if seq == "MVI_00001":
            ET.SubElement(region, "box", left="0", top="0", width="5", height="10")
        sequence_rows = []
        for frame in frames:
            path = m1 / frame.relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{seq}:{frame.frame_num}", encoding="ascii")
            labels = []
            if frame.frame_num == 1:
                labels = ["car"] if seq == "MVI_00001" else ["bus", "van", "others"]
            item = ET.SubElement(
                root, "frame", num=str(frame.frame_num), density=str(len(labels))
            )
            targets = ET.SubElement(item, "target_list")
            for tid, label in enumerate(labels):
                target = ET.SubElement(targets, "target", id=str(tid + 1))
                ET.SubElement(
                    target, "box", left=str(10 * tid), top="0", width="10", height="10"
                )
                ET.SubElement(target, "attribute", vehicle_type=label)
            row = dict.fromkeys(FIELDS, "")
            row.update(
                sequence=seq,
                hf_dir=path.parent.name,
                frame_num=frame.frame_num,
                filename=path.name,
                relative_path=frame.relative_path,
                width=960,
                height=540,
                xml_objects=len(labels),
            )
            for label in ("car", "bus", "van", "others"):
                row[f"xml_{label}"] = labels.count(label)
            sequence_rows.append(row)
        raw = ET.tostring(root)
        (xml_dir / f"{seq}.xml").write_bytes(raw)
        for row in sequence_rows:
            row["xml_sha256"] = sha256(raw).hexdigest()
        rows.extend(sequence_rows)
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(reversed(rows))
    monkeypatch.setattr(
        prepare, "MANIFEST_SHA256", sha256(manifest.read_bytes()).hexdigest()
    )
    run = dataset / "m3" / "synthetic"
    return SimpleNamespace(
        m1=m1, run=run, xml=xml_dir, manifest=manifest, frames=layout
    )


@pytest.fixture
def prepared(corpus):
    from m3.prepare import prepare

    corpus.receipt = prepare(corpus.m1, corpus.run)
    return corpus


@pytest.fixture
def worker():
    from m3.workers import Worker

    return Worker(
        decode=lambda path: path.read_text(encoding="ascii"),
        detector=SimpleNamespace(detect=lambda token: []),
        environment={"engine": "stub", "device": "cpu"},
        conditions={
            "power_mode": "synthetic",
            "power_source": "synthetic",
            "background_load": "stub",
        },
        inspect=lambda: {"torch_threads": "stub", "device": "cpu"},
        verify_weights=lambda: None,
        resources=lambda: {"synthetic": True},
    )
