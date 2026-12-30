"""Post-publication coordinator. This is the only M3 module that imports M2."""

from dataclasses import asdict
from pathlib import Path

from evaluation.evaluator import evaluate
from evaluation.geometry import Box
from evaluation.loader import load_dataset
from evaluation.models import Detection

from . import prepare
from .metadata import Resources, digest, load_json, save_json, utc
from .paths import external
from .storage import rows
from .workers import verify_collection

DISCLOSURE = (
    "project_ignore_v1 is a project convention. The official UA-DETRAC exclusion rule "
    "is unverified. COCO-style results on the selected subset only."
)
VARIANTS = (
    ("primary", "project_ignore_v1", True, True),
    ("strict_boundary", "project_ignore_v1", False, True),
    ("detections_only", "project_ignore_v1", True, False),
    ("off", "off", None, None),
)


def _report(result):
    report = asdict(result)
    report["disclosure"] = DISCLOSURE
    report["ignore_settings"] = {"ignore_policy": result.ignore_settings.policy.value}
    if result.ignore_settings.policy.value != "off":
        report["ignore_settings"].update(
            threshold=result.ignore_settings.threshold,
            inclusive=result.ignore_settings.inclusive,
            apply_to_gt=result.ignore_settings.apply_to_gt,
        )
    for label, values in result.classes.items():
        report["classes"][label].update(ap50=values.ap50, ap50_95=values.ap50_95)
    for label, values in result.coverage.items():
        report["coverage"][label]["fraction"] = values.fraction
    return report


def score(run: Path, manifest: Path, xml_dir: Path, *, resources=None) -> dict:
    """Reject incomplete or mixed runs before opening ground truth. No frame subset option."""
    run = external(run)
    started = utc()
    metadata, sequences = verify_collection(run, "full")
    receipt = load_json(run / "preparation.json")
    if (
        receipt["manifest_sha256"] != prepare.MANIFEST_SHA256
        or receipt["inputs_sha256"]["full"]
        != metadata["config"]["inputs_sha256"]["full"]
    ):
        raise ValueError("manifest or projection receipt mismatch")
    monitor = resources if resources is not None else Resources()
    monitor()
    data = load_dataset(manifest, xml_dir, manifest_sha256=prepare.MANIFEST_SHA256)
    projected = {
        f.key: f.relative_path for subset in sequences.values() for f in subset
    }
    if projected != data.image_paths or projected.keys() != data.frames:
        raise ValueError("ground truth and saved frame keys or paths differ")
    detections = []
    for name, frames in sequences.items():
        for frame, boxes in rows(run / "full" / name, frames):
            for box in boxes:
                detections.append(
                    Detection(
                        frame.key,
                        box.label,
                        box.confidence,
                        Box(box.x1, box.y1, box.x2, box.y2),
                    )
                )
        # Files could change between the initial seal check and the XML join.
        for filename, expected in metadata["sequences"][name]["marker"][
            "sha256"
        ].items():
            if digest(run / "full" / name / filename) != expected:
                raise ValueError("prediction files changed during join")
        monitor()
    results = {}
    for name, policy, inclusive, gt in VARIANTS:
        options = (
            {}
            if policy == "off"
            else dict(threshold=0.5, inclusive=inclusive, apply_to_gt=gt)
        )
        result = evaluate(data, detections, ignore_policy=policy, **options)
        results[name] = _report(result)
        monitor()
    output = {
        "start_utc": started,
        "end_utc": utc(),
        "resource_peaks": monitor(),
        "manifest_sha256": prepare.MANIFEST_SHA256,
        "full_metadata_sha256": digest(run / "full" / "metadata.json"),
        "detector": "YOLO vehicle detections, floating-point boxes",
        "operating_point": {"confidence_gte": 0.4, "iou_gte": 0.5},
        "variants": results,
    }
    directory = run / "scores"
    directory.mkdir(exist_ok=False)
    save_json(directory / "results.json", output)
    return output
