"""Join an M1-format CSV to sequence XML. Image paths are metadata only."""

import csv
import io
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .geometry import HEIGHT, WIDTH, Box
from .models import XML_CLASSES, Dataset, FrameKey, GroundTruth

FIELDS = (
    "sequence hf_dir frame_num filename relative_path width height format mode bytes "
    "sha256 zip_crc32 compressed_size uncompressed_size archive_entry span_sha256 "
    "xml_sha256 xml_objects xml_car xml_bus xml_van xml_others decode_ok verify_ok "
    "exif_orientation"
).split()


def _manifest(raw: bytes):
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if not rows.fieldnames or sorted(rows.fieldnames) != sorted(FIELDS):
        raise ValueError("missing, extra or duplicate manifest columns")
    paths: dict[FrameKey, str] = {}
    seen_paths = set()
    expected = defaultdict(dict)
    sources = {}
    for line, row in enumerate(rows, 2):
        try:
            if None in row or None in row.values():
                raise ValueError("incorrect column count")
            seq, folder = row["sequence"], row["hf_dir"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", seq):
                raise ValueError("invalid sequence")
            if not re.fullmatch(r"detrac_[0-9]+_" + re.escape(seq), folder):
                raise ValueError("invalid sequence folder")
            num = int(row["frame_num"])
            key = (seq, num)
            if num < 1:
                raise ValueError("invalid frame number")
            if key in paths:
                raise ValueError(f"duplicate manifest key {key}")
            if (int(row["width"]), int(row["height"])) != (WIDTH, HEIGHT):
                raise ValueError(f"{key}: expected {WIDTH}x{HEIGHT}")
            name = f"img{num:05d}.jpg"
            path = row["relative_path"].replace("\\", "/")
            if path.casefold() in seen_paths:
                raise ValueError(f"duplicate image path {path}")
            if row["filename"] != name or path != f"images/{folder}/{name}":
                raise ValueError(f"{key}: filename or relative path mismatch")
            source = (folder, row["xml_sha256"])
            if sources.setdefault(seq, source) != source:
                raise ValueError(f"{seq}: inconsistent folder or XML checksum")
            counts = {label: int(row[f"xml_{label}"]) for label in XML_CLASSES}
            if min(counts.values()) < 0 or sum(counts.values()) != int(
                row["xml_objects"]
            ):
                raise ValueError(f"{key}: invalid manifest object counts")
            paths[key] = path
            seen_paths.add(path.casefold())
            expected[seq][num] = counts
        except ValueError as exc:
            raise ValueError(f"manifest row {line}: {exc}") from exc
    if not paths:
        raise ValueError("empty manifest")
    return paths, expected, sources


def _one(parent: ET.Element, tag: str) -> ET.Element:
    children = parent.findall(tag)
    if len(children) != 1:
        raise ValueError(f"expected exactly one {tag} under {parent.tag}")
    return children[0]


def _box(node: ET.Element) -> Box:
    return Box.from_xywh(
        *(float(node.attrib[k]) for k in ("left", "top", "width", "height"))
    )


def _sequence(seq: str, raw: bytes, expected: dict):
    root = ET.fromstring(raw)
    if root.tag != "sequence" or root.get("name") != seq:
        raise ValueError("sequence name mismatch")
    regions = tuple(_box(b) for b in _one(root, "ignored_region").findall("box"))
    seen = set()
    targets = []
    for frame in root.findall("frame"):
        num = int(frame.attrib["num"])
        if num in seen:
            raise ValueError(f"duplicate XML frame {num}")
        if num not in expected:
            raise ValueError(f"missing manifest frame {num}")
        seen.add(num)
        counts = Counter()
        for node in _one(frame, "target_list").findall("target"):
            try:
                target = GroundTruth(
                    (seq, num),
                    int(node.attrib["id"]),
                    _one(node, "attribute").attrib["vehicle_type"],
                    _box(_one(node, "box")),
                )
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"frame {num}, target {node.get('id')}: {exc}"
                ) from exc
            counts[target.label] += 1
            targets.append(target)
        if int(frame.attrib["density"]) != sum(counts.values()):
            raise ValueError(f"frame {num}: density mismatch")
        if any(counts[c] != expected[num][c] for c in XML_CLASSES):
            raise ValueError(f"frame {num}: XML/manifest class counts differ")
    missing = expected.keys() - seen
    if missing:
        raise ValueError(f"missing XML frame {min(missing)} ({len(missing)} missing)")
    return targets, regions


def load_dataset(
    manifest: Path, xml_dir: Path, *, manifest_sha256: str | None = None
) -> Dataset:
    """Read only the CSV and the XML named by its sequence keys, one sequence at a time."""
    raw = manifest.read_bytes()
    if manifest_sha256 is not None and sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("manifest SHA-256 mismatch")
    paths, expected, sources = _manifest(raw)
    targets, regions = [], {}
    for seq, counts in expected.items():
        filename = xml_dir / f"{seq}.xml"
        xml = filename.read_bytes()
        if sha256(xml).hexdigest() != sources[seq][1]:
            raise ValueError(f"{filename}: XML SHA-256 mismatch")
        try:
            items, regions[seq] = _sequence(seq, xml, counts)
        except (ValueError, KeyError, ET.ParseError) as exc:
            raise ValueError(f"{filename}: {exc}") from exc
        targets.extend(items)
    return Dataset(frozenset(paths), tuple(targets), regions, paths)
