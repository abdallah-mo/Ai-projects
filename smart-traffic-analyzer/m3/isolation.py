"""Process-lifetime worker guards. Use in a fresh, OS-restricted process only."""

import os
import sys
from pathlib import Path

from .paths import INPUTS, expected_frames, external, split


def install(m1: Path, run: Path, purpose: str, *, weights: Path | None = None):
    """Block coordinator imports and audit Python file/network access, including os.open."""
    m1 = m1.resolve(strict=True)
    dataset = m1.parent
    run = external(run)
    output = run / purpose
    config = run / "runtime"
    if (
        output.resolve() != output
        or config.resolve() != config
        or run.is_relative_to(m1)
    ):
        raise ValueError("invalid output root")
    inputs = set()
    expected = split(expected_frames())
    for name in INPUTS[purpose]:
        inputs.add(run / "inputs" / f"{name}.txt")
        inputs.update(m1 / f.relative_path for f in expected[name])
    if weights is not None:
        inputs.add(weights)

    forbidden = ("evaluation", "m3.prepare", "m3.scoring")
    if purpose != "timing":
        forbidden += ("src",)

    def blocked(name):
        return any(
            name == prefix or name.startswith(prefix + ".") for prefix in forbidden
        )

    if any(blocked(name) for name in sys.modules):
        raise RuntimeError("worker requires a fresh interpreter")

    class ImportGuard:
        def find_spec(self, fullname, path=None, target=None):
            if blocked(fullname):
                raise ImportError(f"worker import denied: {fullname}")

    def audit(event, args):
        if event in {
            "socket.connect",
            "socket.getaddrinfo",
            "socket.gethostbyname",
            "socket.sendto",
        }:
            raise PermissionError("offline worker")
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).absolute()
        actual = path.resolve()
        if actual != path and (
            path in inputs or actual in inputs or path.is_relative_to(output)
        ):
            raise PermissionError("worker path alias denied")
        if actual in inputs:
            if args[2] & (
                os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            ):
                raise PermissionError("read-only worker input")
            return
        if actual.suffix.lower() in {".xml", ".csv", ".zip", ".7z", ".rar"}:
            raise PermissionError(f"worker file denied: {path}")
        if actual.is_relative_to(output) or actual.is_relative_to(config):
            return
        if actual.is_relative_to(dataset) or actual.is_relative_to(run):
            raise PermissionError(f"worker file denied: {path}")

    sys.meta_path.insert(0, ImportGuard())
    sys.addaudithook(audit)
