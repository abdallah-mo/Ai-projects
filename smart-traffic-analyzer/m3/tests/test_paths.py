import os
from hashlib import sha256

import pytest

from m3 import prepare
from m3.paths import (
    Frame,
    encode,
    expected_frames,
    read_inputs,
    sample_positions,
    split,
)


def test_hand_calculated_positions():
    # 975 / 25 = 39. Midpoints are 19.5 + 39*j.
    assert sample_positions(975) == (
        19,
        58,
        97,
        136,
        175,
        214,
        253,
        292,
        331,
        370,
        409,
        448,
        487,
        526,
        565,
        604,
        643,
        682,
        721,
        760,
        799,
        838,
        877,
        916,
        955,
    )
    assert sample_positions(1030)[:6] == (20, 61, 103, 144, 185, 226)
    with pytest.raises(ValueError):
        sample_positions(24)


def test_approved_sizes_and_selection_without_io():
    plan = split(expected_frames())
    assert {k: len(v) for k, v in plan.items()} == {
        "full": 10790,
        "sample": 200,
        "warmup": 20,
    }
    assert plan["sample"][0] == Frame("MVI_39311", 31)
    assert plan["warmup"] == plan["full"][:20]
    assert set(plan["sample"]).isdisjoint(plan["warmup"])
    assert len(set(plan["sample"])) == 200


def test_projection_is_sorted_path_only_and_immutable(prepared):
    c = prepared
    inputs = c.run / "inputs"
    assert {p.name for p in inputs.iterdir()} == {
        "full.txt",
        "sample.txt",
        "warmup.txt",
    }
    assert (inputs / "full.txt").read_bytes() == encode(c.frames)
    assert (inputs / "sample.txt").read_bytes() == encode(c.frames[1::2])
    assert (inputs / "warmup.txt").read_bytes() == encode(c.frames[:40:2])
    for name, value in c.receipt["inputs_sha256"].items():
        assert sha256((inputs / f"{name}.txt").read_bytes()).hexdigest() == value
    assert (
        read_inputs(c.run, "pilot")[0]["sample"]
        == read_inputs(c.run, "timing")[0]["sample"]
    )
    with pytest.raises(FileExistsError):
        prepare.prepare(c.m1, c.run)


def test_hash_checked_before_parsing():
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.project(b"\xff\xff")


@pytest.mark.parametrize("header", ["filename", "relative_path,relative_path"])
def test_ambiguous_header(header, monkeypatch):
    raw = (header + "\n").encode()
    monkeypatch.setattr(prepare, "MANIFEST_SHA256", sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="column"):
        prepare.project(raw)


@pytest.mark.parametrize(
    "text",
    [
        "../images/detrac_65_MVI_39311/img00001.jpg",
        "C:/images/detrac_65_MVI_39311/img00001.jpg",
        "images/detrac_65_MVI_39311/../img00001.jpg",
        "images/detrac_65_MVI_39311/img00000.jpg",
        "images/detrac_65_MVI_39311/img01506.jpg",
        "images/detrac_65_MVI_39311/img00001.jpg:stream",
        "images/detrac_65_MVI_99999/img00001.jpg",
        "images/detrac_66_MVI_39311/img00001.jpg",
        "images/detrac_65_MVI_39311/img00001.xml",
    ],
)
def test_reject_noncanonical_or_unapproved_paths(text):
    with pytest.raises(ValueError):
        Frame.parse(text)


def test_hard_link_alias_is_rejected(corpus):
    frame = corpus.frames[0]
    os.link(corpus.manifest, corpus.run.parent.parent / "alias")
    with pytest.raises(ValueError, match="unique regular"):
        prepare.prepare(corpus.m1, corpus.run)
    assert not corpus.run.exists()
    os.link(frame.local(corpus.m1), corpus.m1 / "alias")
    with pytest.raises(ValueError, match="unique regular"):
        frame.local(corpus.m1)


@pytest.mark.parametrize("change", ["missing", "duplicate", "extra", "reordered"])
def test_frozen_content_cannot_be_replaced(prepared, change):
    path = prepared.run / "inputs" / "full.txt"
    lines = path.read_bytes().splitlines(keepends=True)
    if change == "missing":
        lines.pop()
    elif change == "duplicate":
        lines[0] = lines[1]
    elif change == "extra":
        lines.append(b"images/detrac_1_MVI_00001/img00051.jpg\n")
    else:
        lines.reverse()
    path.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="frozen"):
        read_inputs(prepared.run, "full")


@pytest.mark.parametrize("change", ["missing", "duplicate", "extra"])
def test_projection_requires_exact_keys(layout, change):
    changed = {
        "missing": layout[:-1],
        "duplicate": (layout[1], *layout[1:]),
        "extra": (*layout, layout[-1]),
    }
    with pytest.raises(ValueError, match="exactly once"):
        split(changed[change])
