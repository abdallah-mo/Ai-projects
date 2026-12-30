"""Coordinator only. Verify the pinned M1 file before projecting relative_path."""

import csv
import io
from hashlib import sha256
from pathlib import Path

from .metadata import save_json
from .paths import Frame, encode, external, regular, split

MANIFEST_SHA256 = "e410e60b238d2a0fbe6f7eaed2e2ead4ec85eec55a6ec61093d1799d2b67d7ec"


def project(raw: bytes) -> tuple[Frame, ...]:
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("M1 manifest SHA-256 mismatch")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    if header.count("relative_path") != 1:
        raise ValueError("expected exactly one relative_path column")
    column = header.index("relative_path")
    frames = []
    for row in reader:
        if len(row) != len(header):
            raise ValueError("malformed manifest row")
        frames.append(Frame.parse(row[column].replace("\\", "/")))
    return tuple(sorted(frames))


def prepare(m1: Path, run: Path) -> dict:
    """Create once. The receipt stays with the coordinator, outside worker inputs."""
    m1 = m1.resolve(strict=True)
    run = external(run)
    if run.is_relative_to(m1):
        raise ValueError("keep run outputs separate from M1")
    manifest = regular(m1 / "artifacts" / "m1_manifest.csv")
    lists = split(project(manifest.read_bytes()))
    for frame in lists["full"]:
        frame.local(m1)  # containment and file identity only, no image reads
    target = run / "inputs"
    target.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, frames in lists.items():
        raw = encode(frames)
        with (target / f"{name}.txt").open("xb") as output:
            output.write(raw)
        hashes[name] = sha256(raw).hexdigest()
    receipt = {"manifest_sha256": MANIFEST_SHA256, "inputs_sha256": hashes}
    save_json(run / "preparation.json", receipt)
    return receipt
