"""Optional, read-only M0/M1 reconciliation. Run separately from the synthetic suite."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .loader import load_dataset

MANIFEST_SHA256 = "e410e60b238d2a0fbe6f7eaed2e2ead4ec85eec55a6ec61093d1799d2b67d7ec"

# M0 section 7.2: frames, target boxes, ignore boxes.
SEQUENCES = {
    "MVI_39311": (1505, 22457, 7),
    "MVI_39371": (1390, 6491, 2),
    "MVI_40701": (1130, 15879, 2),
    "MVI_40711": (1030, 7829, 3),
    "MVI_40761": (2030, 20981, 2),
    "MVI_40775": (975, 11165, 6),
    "MVI_40863": (1670, 32703, 5),
    "MVI_40903": (1060, 22364, 5),
}


def check(label, actual, reference):
    if actual != reference:
        raise SystemExit(f"FAIL {label}: observed {actual}, expected {reference}")
    print(f"PASS {label}: {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    root = parser.parse_args().dataset_root
    manifest = root / "m1" / "artifacts" / "m1_manifest.csv"
    xml_dir = root / "annotations" / "test-xml" / "DETRAC-Test-Annotations-XML"
    try:
        check(
            "manifest SHA-256",
            sha256(manifest.read_bytes()).hexdigest(),
            MANIFEST_SHA256,
        )
        data = load_dataset(manifest, xml_dir, manifest_sha256=MANIFEST_SHA256)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"FAIL structural validation: {exc}") from exc
    check("sequences", len(data.regions), 8)
    if data.regions.keys() != SEQUENCES.keys():
        raise SystemExit(f"FAIL unexpected sequence set: {sorted(data.regions)}")
    print("PASS all selected XML SHA-256 values match the manifest")
    totals = Counter(t.frame[0] for t in data.targets)
    for seq, reference in SEQUENCES.items():
        nums = {n for s, n in data.frames if s == seq}
        check(
            f"{seq} (frames, targets, ignores)",
            (len(nums), totals[seq], len(data.regions[seq])),
            reference,
        )
        if nums != set(range(1, reference[0] + 1)):
            raise SystemExit(f"FAIL nonconsecutive frame numbers: {seq}")
    check(
        "manifest rows / XML frames joined 1:1 (960x540 metadata)",
        len(data.frames),
        10790,
    )
    check("target boxes", len(data.targets), 139869)
    classes = Counter(t.label for t in data.targets)
    for label, count in {
        "car": 104552,
        "bus": 23050,
        "van": 7740,
        "others": 4527,
    }.items():
        check(label, classes[label], count)
    check("ignored boxes", sum(map(len, data.regions.values())), 32)
    check("out-of-bounds targets", data.clipped_target_count, 15401)
    check("out-of-bounds ignored boxes", data.clipped_region_count, 16)


if __name__ == "__main__":
    main()
