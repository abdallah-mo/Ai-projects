"""Score one trusted, sealed full collection against M1 and official XML. Read only."""

import argparse
import json
from array import array
from collections import Counter, defaultdict
from dataclasses import asdict
from math import fsum
from pathlib import Path

import numpy as np
import psutil

from evaluation.coverage import Coverage, count_diagnostic_fps, coverage
from evaluation.evaluator import ClassResult, Result, _would_match
from evaluation.geometry import Box, iou
from evaluation.loader import load_dataset
from evaluation.matching import IgnorePolicy, IgnoreSettings, Match, match_class
from evaluation.metrics import (
    OPERATING_CONFIDENCE,
    OPERATING_IOU,
    THRESHOLDS,
    OperatingPoint,
    mean_or_undefined,
)
from evaluation.models import DIAGNOSTIC, MAIN, XML_CLASSES, Detection
from m3 import paths, prepare, storage
from m3.metadata import RAM_BUDGET, SEED, digest
from m3.scoring import VARIANTS, _report
from m3.workers import groups, verify_collection

MAX_PROCESS_BYTES = 750_000_000


def _ap(tp_indices, support):
    """M2 average_precision over only the TP positions in the global ranking."""
    if not support:
        return None
    samples = [0.0] * 101
    envelope = 0.0
    for tp in range(len(tp_indices), 0, -1):
        rank = int(tp_indices[tp - 1]) + 1
        envelope = max(envelope, tp / rank)
        low = (tp - 1) * 100 // support + 1
        high = tp * 100 // support
        for j in range(low, high + 1):
            samples[j] = envelope
    samples[0] = envelope
    return fsum(samples) / 101


class _Ranking:
    """Append in original stream order. The array index is the stable tie breaker."""

    def __init__(self):
        self.confidence = array("d")
        self.masks = array("H")

    def result(self, support, check):
        scores = np.frombuffer(self.confidence, dtype=np.float64)
        # Reversing an ascending sort would reverse confidence ties.
        order = np.argsort(-scores, kind="stable")
        flags = np.frombuffer(self.masks, dtype=np.uint16)[order]
        operating = int(np.count_nonzero(scores >= OPERATING_CONFIDENCE))
        del order
        ap = {}
        for bit, threshold in enumerate(THRESHOLDS):
            check()
            ap[threshold] = _ap(np.flatnonzero(flags & (1 << bit)), support)
        # The operating set is a prefix of the IoU=.50 assignment.
        tp = int(np.count_nonzero(flags[:operating] & 1))
        point = OperatingPoint(
            tp,
            operating - tp,
            support - tp,
            tp / operating if operating else None,
            tp / support if support else None,
        )
        return ClassResult(support, point, ap)


class _Policy:
    def __init__(self, policy, inclusive, gt):
        self.settings = (
            IgnoreSettings(IgnorePolicy.OFF)
            if policy == "off"
            else IgnoreSettings(IgnorePolicy(policy), 0.5, inclusive, gt)
        )
        self.rankings = {label: _Ranking() for label in MAIN}
        self.support = Counter()
        self.ignored_gt = dict.fromkeys(XML_CLASSES, 0)
        self.ignored = self.would_match = self.overlapping = 0
        self.covered = {label: Counter() for label in DIAGNOSTIC}

    def frame(self, data, targets, original, possible):
        kept = []
        for t in targets:
            if self.settings.removes(data, t):
                self.ignored_gt[t.label] += 1
            else:
                kept.append(t)
                self.support[t.label] += 1
        predictions = {}
        removed = set()
        for index, d in enumerate(original):
            if self.settings.removes(data, d):
                removed.add(d)
                self.ignored += 1
            else:
                predictions[index] = d

        self.would_match += _would_match(kept, [original[i] for i in possible], removed)
        for label, counts in coverage(kept, predictions.values()).items():
            self.covered[label].update(asdict(counts))

        # Match in M2's stable order, then record each TP at its original row
        # position. Even repeated references to the same Detection stay distinct.
        masks = [0] * len(original)
        for label in MAIN:
            positions = [
                i for i in possible if i in predictions and original[i].label == label
            ]
            if not positions:
                continue
            positions.sort(key=lambda i: -original[i].confidence)
            candidates = [original[i] for i in positions]
            for bit, threshold in enumerate(THRESHOLDS):
                matches = match_class(kept, candidates, label, threshold)
                for i, match in zip(positions, matches, strict=True):
                    if match.tp:
                        masks[i] |= 1 << bit
        fps = []
        for index, d in predictions.items():
            if d.label in MAIN:
                ranking = self.rankings[d.label]
                mask = masks[index]
                ranking.confidence.append(d.confidence)
                ranking.masks.append(mask)
                if d.confidence >= OPERATING_CONFIDENCE and not mask & 1:
                    fps.append(Match(d, None))
        self.overlapping += count_diagnostic_fps(kept, fps)

    def finish(self, data, clipped, check):
        classes = {}
        warnings = []
        for label in MAIN:
            result = self.rankings[label].result(self.support[label], check)
            classes[label] = result
            if not result.support:
                warnings.append(
                    f"{label}: no ground truth; recall, AP and two-class mAP undefined"
                )
            if result.operating.precision is None:
                warnings.append(
                    f"{label}: no operating-point predictions; precision undefined"
                )
        diagnostics = {key: Coverage(**counts) for key, counts in self.covered.items()}
        for label, group in diagnostics.items():
            if group.fraction is None:
                warnings.append(f"{label}: no targets; coverage undefined")
        return Result(
            frames=len(data.frames),
            classes=classes,
            map50=mean_or_undefined([classes[c].ap50 for c in MAIN]),
            map50_95=mean_or_undefined([classes[c].ap50_95 for c in MAIN]),
            coverage=diagnostics,
            unmatched_overlapping_van_or_others=self.overlapping,
            clipped_targets=data.clipped_target_count,
            clipped_detections=clipped,
            clipped_regions=data.clipped_region_count,
            ignore_settings=self.settings,
            ignored_detections=self.ignored,
            ignored_ground_truth=self.ignored_gt,
            ignored_detections_would_match=self.would_match,
            warnings=tuple(warnings),
        )


def _evaluate(data, frames, check):
    targets = defaultdict(list)
    for target in data.targets:
        targets[target.frame].append(target)
    variants = {name: _Policy(*options) for name, *options in VARIANTS}
    clipped = 0
    for key, original in frames:
        check()
        clipped += sum(d.original != d.box for d in original)
        # A record with no same-class IoU >= .50 before filtering cannot
        # claim a target at any threshold, even during the ignore replay.
        possible = [
            i
            for i, d in enumerate(original)
            if d.label in MAIN
            and any(
                t.label == d.label and iou(d.box, t.box) >= OPERATING_IOU
                for t in targets[key]
            )
        ]
        for policy in variants.values():
            policy.frame(data, targets[key], original, possible)
    return {
        name: policy.finish(data, clipped, check) for name, policy in variants.items()
    }


def _frames(run, expected):
    for name, frames in groups(expected).items():
        for frame, boxes in storage.rows(run / "full" / name, frames):
            yield frame.key, [
                Detection(frame.key, b.label, b.confidence, Box(b.x1, b.y1, b.x2, b.y2))
                for b in boxes
            ]


def _check_memory():
    memory = psutil.Process().memory_info()
    system = psutil.virtual_memory()
    if (
        getattr(memory, "peak_wset", memory.rss) > MAX_PROCESS_BYTES
        or system.total - system.available > RAM_BUDGET
    ):
        raise MemoryError("Lite scoring memory budget exceeded")


def _checked_collection(run, metadata_sha256):
    if digest(run / "full" / "metadata.json") != metadata_sha256:
        raise ValueError("full metadata SHA-256 mismatch")
    metadata, _ = verify_collection(run, "full")
    if (
        metadata["config"]["seed"] != SEED
        or metadata["retries"] != 0
        or len(metadata["attempts"]) != 1
        or metadata["degenerate"]["stop_reason"] is not None
    ):
        raise ValueError("expected a single completed attempt with seed 0")
    return metadata


def score(run: Path, manifest: Path, xml_dir: Path, *, metadata_sha256: str) -> dict:
    """Validate the full worker seal before opening XML and again after the join."""
    run = paths.external(run)
    _check_memory()
    metadata = _checked_collection(run, metadata_sha256)
    expected = paths.expected_frames()
    data = load_dataset(manifest, xml_dir, manifest_sha256=prepare.MANIFEST_SHA256)
    if data.image_paths != {f.key: f.relative_path for f in expected}:
        raise ValueError("ground truth and frozen frame paths differ")
    results = _evaluate(data, _frames(run, expected), _check_memory)
    if _checked_collection(run, metadata_sha256) != metadata:
        raise ValueError("collection changed during scoring")
    _check_memory()
    variants = {}
    for name, result in results.items():
        report = _report(result)
        points = [item.operating for item in result.classes.values()]
        tp = sum(p.tp for p in points)
        positives = sum(p.tp + p.fp for p in points)
        support = sum(p.tp + p.fn for p in points)
        report["pooled_precision"] = tp / positives if positives else None
        report["pooled_recall"] = tp / support if support else None
        variants[name] = report
    return {
        "protocol": "M3-Lite-portable-score-v1",
        "execution_model": "trusted_local",
        "os_isolation": "not_verified",
        "strict_protocol_compliance": False,
        "manifest_sha256": prepare.MANIFEST_SHA256,
        "full_metadata_sha256": metadata_sha256,
        "frames_at_cap": sum(
            s["marker"]["counts"]["frames_at_cap"]
            for s in metadata["sequences"].values()
        ),
        "degenerate": metadata["degenerate"],
        "operating_point": {
            "confidence_gte": OPERATING_CONFIDENCE,
            "iou_gte": OPERATING_IOU,
        },
        "variants": variants,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collection",
        type=Path,
        required=True,
        help="root containing inputs/ and full/",
    )
    parser.add_argument(
        "--metadata-sha256",
        required=True,
        help="independent trusted digest of full/metadata.json",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--xml-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = score(
            args.collection,
            args.manifest,
            args.xml_dir,
            metadata_sha256=args.metadata_sha256,
        )
    except (OSError, ValueError, KeyError, MemoryError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
