"""Portable CPU timing. Only --measure starts workers. No model imports at startup."""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from m3 import paths, replay, timing
from m3.metadata import CLASSES, SEED, Resources, digest, settings
from m3.workers import Worker

WEIGHTS = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
PROJECT = Path(__file__).resolve().parent


def _weights(path):
    if path.name != "yolov8n.pt" or digest(path) != WEIGHTS:
        raise ValueError("expected the published local yolov8n.pt and SHA-256")


def _build(weights):
    """Called only in a fresh child with an isolated cache directory."""
    _weights(weights)
    if version("ultralytics") != "8.4.127":
        raise ValueError("expected Ultralytics 8.4.127")
    resources = Resources()
    resources()
    import cv2
    import numpy as np
    import torch
    import torchvision

    from src.detector import VehicleDetector

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    detector = VehicleDetector(model_path=str(weights), confidence=0.4, device="cpu")
    if any(detector.model.names[k] != label for k, label in CLASSES.items()):
        raise ValueError("unexpected class mapping")
    options = settings("timing")

    def inspect():
        predictor = detector.model.predictor
        args = vars(predictor.args)
        if (
            any(args.get(k) != v for k, v in options.items())
            or predictor.model.end2end
            or predictor.pixels != 384 * 640
            or predictor.model.fp16
            or predictor.device.type != "cpu"
        ):
            raise ValueError("unexpected timing profile")
        return {
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
        }

    def decode(path):
        frame = cv2.imdecode(
            np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if frame is None or frame.shape != (540, 960, 3):
            raise ValueError("expected a 960x540 BGR image")
        return frame

    environment = {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "ultralytics": version("ultralytics"),
        "psutil": version("psutil"),
        "settings": options,
        "seed": SEED,
        "weights_sha256": WEIGHTS,
        "wrapper_sha256": digest(PROJECT / "src/detector.py"),
    }
    return Worker(
        decode, detector, environment, {}, inspect, lambda: _weights(weights), resources
    )


def measure(m1, worker, *, clock=time.perf_counter_ns):
    """One repeat. Loop time includes path resolution and between-frame checks."""
    replay.plan()
    plan = paths.split(paths.expected_frames())
    warmup, sample = plan["warmup"], plan["sample"]
    count = 0
    start = stop = profile = None
    worker.verify_weights()

    def observe():
        nonlocal count, start, stop, profile
        count += 1
        if count == len(warmup) + len(sample):
            stop = clock()
        current = worker.inspect()
        if profile is None:
            profile = current
        if current != profile or worker.warnings:
            raise ValueError("profile changed or predictor stage missing")
        worker.resources()
        if count == len(warmup):
            start = clock()

    rows = timing.measure(m1, worker, warmup, sample, clock=clock, observe=observe)
    worker.verify_weights()
    if start is None or stop is None or count != len(warmup) + len(sample):
        raise ValueError("incomplete repeat")
    loop_ns = stop - start
    summary, rate = replay.repeat(rows, sample, loop_ns)
    return dict(
        environment=worker.environment,
        profile=profile,
        warmup=len(warmup),
        frames=len(rows),
        loop_ns=loop_ns,
        actual_fps=rate,
        summary=summary,
    )


def _child():
    m1, weights, cache = map(Path, sys.argv[1:])
    # Python -c resolves the empty import path against the current directory.
    sys.path.insert(0, str(PROJECT))
    os.chdir(cache)
    os.environ.update(
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        CUDA_VISIBLE_DEVICES="-1",
        YOLO_CONFIG_DIR=str(cache),
        MPLCONFIGDIR=str(cache / "mpl"),
        TORCH_HOME=str(cache / "torch"),
        XDG_CACHE_HOME=str(cache / "cache"),
    )
    with redirect_stdout(sys.stderr):
        result = measure(m1, _build(weights))
    print(json.dumps(result, allow_nan=False))


def series(m1, weights):
    m1, weights = m1.resolve(strict=True), weights.resolve(strict=True)
    _weights(weights)
    selected = replay.plan()
    repeats = []
    for i in timing.REPEATS:
        with TemporaryDirectory(prefix="m3-timing-") as cache:
            child = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from m3_lite_timing import _child; _child()",
                    str(m1),
                    str(weights),
                    cache,
                ],
                cwd=PROJECT,
                check=True,
                timeout=600,
                stdout=subprocess.PIPE,
            )
        result = json.loads(child.stdout)
        if (
            result["frames"] != selected["sample"]["frames"]
            or result["warmup"] != selected["warmup"]["frames"]
            or result["loop_ns"] <= 0
            or result["summary"]["detector"]["n"] != result["frames"]
        ):
            raise ValueError("invalid repeat")
        if repeats and any(
            result[k] != repeats[0][k] for k in ("profile", "environment")
        ):
            raise ValueError("inconsistent repeats")
        repeats.append(dict(repeat=i, **result))
    return dict(
        protocol="M3-Lite-portable-timing-v1",
        execution_model="trusted_local",
        os_isolation="not_verified",
        strict_protocol_compliance=False,
        repeats=repeats,
        actual_fps=sum(r["frames"] for r in repeats)
        * 1e9
        / sum(r["loop_ns"] for r in repeats),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measure",
        required=True,
        action="store_true",
        help="authorize three live CPU repeats",
    )
    parser.add_argument(
        "--m1", type=Path, required=True, help="M1 root containing images/"
    )
    parser.add_argument("--weights", type=Path, required=True, help="local yolov8n.pt")
    args = parser.parse_args()
    try:
        result = series(args.m1, args.weights)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
