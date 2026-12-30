"""Explicit, future B2 entry point. Importing this module never imports a model package."""

import json
import logging
import os
import platform
import random
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

from . import isolation
from .metadata import CLASSES, SEED, Resources, digest, fingerprint, settings
from .paths import external, read_inputs
from .storage import DegenerateDetection, Prediction, classify_degeneracy
from .timing import REPEATS, run_repeat
from .workers import Worker, collect


def make_returned_detection(
    cls, confidence, corners
) -> Prediction | DegenerateDetection:
    """Validate one returned box and route degenerate geometry separately from Prediction."""
    if not isinstance(cls, (int, float)) or isinstance(cls, bool) or cls not in CLASSES:
        raise ValueError(f"unexpected class ID: {cls}")
    values = tuple(corners)
    if len(values) != 4:
        raise ValueError("expected four box coordinates")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values)
    ):
        raise ValueError("confidence and coordinates must be numeric")
    label = CLASSES[cls]
    conf = float(confidence)
    x1, y1, x2, y2 = (float(v) for v in values)
    reason = classify_degeneracy(x1, y1, x2, y2)
    if reason is not None:
        return DegenerateDetection(label, int(cls), conf, x1, y1, x2, y2, reason)
    return Prediction(label, conf, x1, y1, x2, y2)


class FloatDetector:
    def __init__(self, model, options):
        self.model = model
        self.options = options

    def detect(self, image):
        (result,) = self.model.predict(image, **self.options)
        boxes = result.boxes
        if boxes is None:
            raise ValueError("missing detection output")
        predictions = []
        for cls, confidence, corners in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
        ):
            predictions.append(make_returned_detection(cls, confidence, corners))
        return predictions


class _Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def run_b2(
    m1: Path,
    run: Path,
    purpose: str,
    *,
    weights: Path,
    weights_sha256: str,
    source: str,
    conditions: dict,
    approved_profile: str | None = None,
    repeat: int | None = None,
) -> dict:
    """One authorized operation in a fresh offline process with dataset ACLs.

    Supply the approved pilot's resolved profile SHA-256 for full collection and each
    timing repeat. No implicit download, scoring, advance to the next phase or retry.
    """
    if purpose not in ("pilot", "full", "timing"):
        raise ValueError("invalid purpose")
    if purpose == "timing" and (type(repeat) is not int or repeat not in REPEATS):
        raise ValueError("choose a timing repeat")
    if purpose != "pilot" and not re.fullmatch(r"[0-9a-f]{64}", approved_profile or ""):
        raise ValueError("approved pilot profile required")
    if not all(
        conditions.get(k) for k in ("power_mode", "power_source", "background_load")
    ):
        raise ValueError("record power mode, AC/battery state and background load")
    if (
        not weights.is_absolute()
        or weights.name != "yolov8n.pt"
        or not source.strip()
        or not re.fullmatch(r"[0-9a-f]{64}", weights_sha256)
    ):
        raise ValueError(
            "trusted absolute yolov8n.pt path, source and lowercase SHA-256 required"
        )
    if "ultralytics" in sys.modules:
        raise RuntimeError("start a fresh process for each worker")
    start = time.perf_counter()
    run = external(run)
    isolation.install(m1, run, purpose, weights=weights)
    read_inputs(run, purpose)

    def verify_weights():
        if digest(weights) != weights_sha256:
            raise ValueError("weights SHA-256 mismatch")

    verify_weights()
    (run / "runtime" / "Ultralytics").mkdir(parents=True, exist_ok=True)
    os.environ.update(
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        YOLO_CONFIG_DIR=str(run / "runtime"),
        CUDA_VISIBLE_DEVICES="-1",
    )
    resources = Resources()
    resources()
    import cv2
    import numpy as np
    import torch
    import torchvision

    if version("ultralytics") != "8.4.127":
        raise RuntimeError("Ultralytics version differs from approved design")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    options = settings(purpose)
    if purpose == "timing":
        from src.detector import VehicleDetector

        detector = VehicleDetector(
            model_path=str(weights), confidence=0.4, device="cpu"
        )
    else:
        from ultralytics import YOLO

        detector = FloatDetector(YOLO(str(weights)), options)

    warnings = _Warnings()
    logging.getLogger("ultralytics").addHandler(warnings)
    model = detector.model
    if any(model.names[k] != v for k, v in CLASSES.items()):
        raise ValueError("weights class mapping mismatch")
    environment = {
        "weights": {"path": str(weights), "source": source, "sha256": weights_sha256},
        "os": platform.platform(),
        "cpu": platform.processor(),
        "device": "cpu",
        "cv2_path": cv2.__file__,
        "versions": {
            "python": platform.python_version(),
            "cv2": cv2.__version__,
            "ultralytics": version("ultralytics"),
            "psutil": version("psutil"),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "numpy": np.__version__,
        },
    }
    tensor = {}

    def capture_input(module, args):
        image = args[0]
        tensor.update(
            shape=list(image.shape), dtype=str(image.dtype), device=str(image.device)
        )

    # Inspect the actual tensor on setup/warm-up, remove the hook before timed frames.
    handle = model.model.register_forward_pre_hook(capture_input)

    def inspect():
        handle.remove()
        predictor = model.predictor
        args = vars(predictor.args)
        if any(args.get(k) != value for k, value in options.items()):
            raise ValueError("effective predictor arguments differ from design")
        if (
            tensor.get("device") != "cpu"
            or tensor.get("dtype") != "torch.float32"
            or tensor["shape"][:2] != [1, 3]
            or predictor.model.end2end
            or predictor.pixels != tensor["shape"][-2] * tensor["shape"][-1]
        ):
            raise ValueError("unexpected device, precision, input shape or NMS mode")
        # With torchvision loaded, installed 8.4.127 selects its NMS on CPU.
        shared = {
            "tensor": tensor.copy(),
            "nms": "torchvision.ops.nms",
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "settings": {k: v for k, v in options.items() if k != "conf"},
        }
        profile = fingerprint({"environment": environment, **shared})
        if approved_profile is not None and approved_profile != profile:
            raise ValueError("pilot profile mismatch")
        return {
            **shared,
            "profile_sha256": profile,
            "predictor_args": json.loads(json.dumps(args, default=str)),
        }

    def decode(path):
        # Python opens the listed file under the audit hook; OpenCV receives bytes only.
        image = cv2.imdecode(
            np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image is None or image.shape != (540, 960, 3):
            raise ValueError(f"invalid decoded frame: {path}")
        return image

    provenance = environment.copy()
    if purpose == "timing":
        provenance["wrapper_sha256"] = digest(
            Path(sys.modules["src.detector"].__file__).resolve()
        )
    worker = Worker(
        decode,
        detector,
        provenance,
        conditions,
        inspect,
        verify_weights,
        resources,
        time.perf_counter() - start,
        warnings.messages,
    )
    if purpose == "timing":
        return run_repeat(m1, run, worker, repeat)
    return collect(m1, run, purpose, worker)
