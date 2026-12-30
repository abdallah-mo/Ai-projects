"""Started with -I -S -B by test_isolation.py. Only synthetic file tokens are visible."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    m1, run = map(Path, sys.argv[1:3])
    purpose = sys.argv[3]
    opened = []

    def audit(event, args):
        if event == "import" and args[0].split(".")[0] in {
            "torch",
            "src",
            "cv2",
            "ultralytics",
        }:
            raise AssertionError("model dependency in synthetic worker")
        if event == "open" and not isinstance(args[0], int):
            path = Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(m1.parent) and not path.is_relative_to(
                run / purpose
            ):
                opened.append(path.relative_to(m1.parent).as_posix())

    sys.addaudithook(audit)
    from m3 import isolation, paths

    paths.SEQUENCES.clear()
    paths.SEQUENCES.update(MVI_00001=(1, 50), MVI_00002=(2, 50))
    isolation.install(m1, run, purpose)
    from m3.storage import Prediction
    from m3.timing import run_repeat
    from m3.workers import Worker, collect

    seen = []

    def detect(token):
        seen.append(token)
        return [Prediction("truck", 0.125, 1.25, 2.5, 8.0, 9.75)]

    worker = Worker(
        decode=lambda path: path.read_text(encoding="ascii"),
        detector=SimpleNamespace(detect=detect),
        environment={"engine": "stub"},
        conditions={},
        inspect=lambda: {"engine": "stub"},
        verify_weights=lambda: None,
        resources=dict,
    )
    if purpose == "timing":
        run_repeat(m1, run, worker, 1)
    else:
        collect(m1, run, purpose, worker)
    successful_opens = opened.copy()
    assert not {
        "evaluation",
        "ultralytics",
        "src",
        "m3.prepare",
        "m3.scoring",
    }.intersection(sys.modules)

    # Negative controls run after the successful worker, under the same guard.
    denied = []
    for name in ("evaluation.loader", "m3.prepare", "m3.scoring"):
        try:
            __import__(name)
        except ImportError as exc:
            assert "worker import denied" in str(exc)
            denied.append(name)
        else:
            raise AssertionError(f"forbidden import succeeded: {name}")
    probes = {
        "manifest": m1 / "artifacts" / "m1_manifest.csv",
        "xml": m1.parent / "annotations" / "MVI_00001.xml",
        "archive": m1.parent / "annotations" / "annotations.zip",
        "escape": m1 / "images" / ".." / "artifacts" / "m1_manifest.csv",
        "unlisted": m1 / "images" / "unlisted.jpg",
        "receipt": run / "preparation.json",
    }
    for name, path in probes.items():
        try:
            path.read_bytes()
        except PermissionError as exc:
            assert "worker file denied" in str(exc)
            denied.append(name)
        else:
            raise AssertionError(f"forbidden read succeeded: {name}")
    print(json.dumps(dict(opened=successful_opens, seen=seen, denied=denied)))


if __name__ == "__main__":
    main()
