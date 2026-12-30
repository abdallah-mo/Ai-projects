"""M1-shaped synthetic fixtures under pytest's temporary directory only."""

import csv
import xml.etree.ElementTree as ET
from hashlib import sha256

import pytest

from ..loader import FIELDS, load_dataset


def add_box(node, coords):
    keys = ("left", "top", "width", "height")
    ET.SubElement(node, "box", dict(zip(keys, map(str, coords))))


@pytest.fixture
def sample(tmp_path):
    """Return a writer for tiny (sequence, frame number) fixtures, never JPEGs."""

    def make(
        keys=(("S1", 1),),
        *,
        objects=None,
        regions=(),
        change_rows=None,
        change_xml=None,
        omit_column=None,
    ):
        if objects is None:
            objects = [(1, "car", (0, 0, 10, 10))]
        rows = []
        for index, seq in enumerate(sorted({s for s, _ in keys}), 1):
            root = ET.Element("sequence", name=seq)
            ignored = ET.SubElement(root, "ignored_region")
            for coords in regions:
                add_box(ignored, coords)
            folder = f"detrac_{index}_{seq}"
            for s, n in keys:
                if s != seq:
                    continue
                frame = ET.SubElement(
                    root, "frame", num=str(n), density=str(len(objects))
                )
                targets = ET.SubElement(frame, "target_list")
                name = f"img{n:05d}.jpg"
                row = dict.fromkeys(FIELDS, "")
                row.update(
                    sequence=seq,
                    hf_dir=folder,
                    frame_num=n,
                    filename=name,
                    relative_path=f"images/{folder}/{name}",
                    width=960,
                    height=540,
                    xml_objects=len(objects),
                    xml_car=0,
                    xml_bus=0,
                    xml_van=0,
                    xml_others=0,
                )
                for tid, label, coords in objects:
                    node = ET.SubElement(targets, "target", id=str(tid))
                    add_box(node, coords)
                    ET.SubElement(node, "attribute", vehicle_type=label)
                    # For invalid label tests keep the manifest independently valid.
                    column = f"xml_{label}"
                    row[column if column in row else "xml_car"] += 1
                rows.append(row)
            if change_xml:
                change_xml(root)
            raw = ET.tostring(root, encoding="utf-8")
            (tmp_path / f"{seq}.xml").write_bytes(raw)
            for row in rows:
                if row["sequence"] == seq:
                    row["xml_sha256"] = sha256(raw).hexdigest()
        if change_rows:
            change_rows(rows)
        path = tmp_path / "synthetic.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            fields = [name for name in FIELDS if name != omit_column]
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return path, tmp_path

    return make


@pytest.fixture
def load(sample):
    def read(*args, **kwargs):
        return load_dataset(*sample(*args, **kwargs))

    return read
