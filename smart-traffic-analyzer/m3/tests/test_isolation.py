import ast
import json
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import pytest

from m3 import prepare


@contextmanager
def deny_unlisted(dataset, allowed):
    """Windows kernel deny-sharing handles, held by the parent for the child lifetime."""
    if sys.platform != "win32":
        # The independent Python audit tests still run on other operating systems.
        yield
        return
    import ctypes
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        w.LPCWSTR,
        w.DWORD,
        w.DWORD,
        w.LPVOID,
        w.DWORD,
        w.DWORD,
        w.HANDLE,
    ]
    create.restype = w.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [w.HANDLE]
    close.restype = w.BOOL
    handles = []
    try:
        for path in dataset.rglob("*"):
            if path.is_file() and path not in allowed:
                handle = create(str(path), 0x80000000, 0, None, 3, 0x80, None)
                if handle == w.HANDLE(-1).value:
                    raise ctypes.WinError(ctypes.get_last_error())
                handles.append(handle)
        # Check the OS restriction independently of any Python audit hook.
        with pytest.raises(PermissionError):
            (dataset / "m1" / "artifacts" / "m1_manifest.csv").read_bytes()
        yield
    finally:
        for handle in handles:
            close(handle)


def isolated(c, purpose, run):
    frames = c.frames
    if purpose == "timing":
        frames = c.frames[:40:2] + c.frames[1::2]
        lists = ("warmup", "sample")
    elif purpose == "pilot":
        frames = c.frames[1::2]
        lists = ("sample",)
    else:
        lists = ("full",)
    inputs = [run / "inputs" / f"{name}.txt" for name in lists]
    inputs.extend(c.m1 / f.relative_path for f in frames)
    child = Path(__file__).with_name("isolation_child.py")
    with deny_unlisted(c.m1.parent, set(inputs)):
        process = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                str(child),
                str(c.m1),
                str(run),
                purpose,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["seen"] == [f"{f.sequence}:{f.frame_num}" for f in frames]
    assert result["opened"] == [p.relative_to(c.m1.parent).as_posix() for p in inputs]
    assert result["denied"] == [
        "evaluation.loader",
        "m3.prepare",
        "m3.scoring",
        "manifest",
        "xml",
        "archive",
        "escape",
        "unlisted",
        "receipt",
    ]
    return result["seen"]


@pytest.mark.parametrize("purpose", ["pilot", "timing", "full"])
def test_only_projected_inputs_visible_in_fresh_process(prepared, purpose):
    c = prepared
    (c.m1 / "images" / "unlisted.jpg").write_bytes(b"forbidden synthetic token")
    isolated(c, purpose, c.run)


def test_changed_annotations_cannot_affect_inputs_or_predictions(prepared, monkeypatch):
    c = prepared
    before = isolated(c, "full", c.run)
    xml = c.xml / "MVI_00001.xml"
    xml.write_bytes(b"<different/>")
    # Change the actual count field in an otherwise identical synthetic manifest.
    import csv

    with c.manifest.open(encoding="utf-8-sig", newline="") as stream:
        content = list(csv.reader(stream))
    content[1][content[0].index("xml_car")] = "999"
    with c.manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(content)
    monkeypatch.setattr(
        prepare, "MANIFEST_SHA256", sha256(c.manifest.read_bytes()).hexdigest()
    )
    other = c.run.with_name("changed")
    receipt = prepare.prepare(c.m1, other)
    assert receipt["manifest_sha256"] != c.receipt["manifest_sha256"]
    assert receipt["inputs_sha256"] == c.receipt["inputs_sha256"]
    assert isolated(c, "full", other) == before
    for path in (c.run / "full").glob("*/*.jsonl"):
        assert path.read_bytes() == (other / path.relative_to(c.run)).read_bytes()


def test_worker_dependency_boundary_and_lazy_imports():
    package = Path(__file__).resolve().parents[1]
    for path in package.glob("*.py"):
        if path.name in {"prepare.py", "scoring.py"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        lazy = {
            node
            for fn in tree.body
            if isinstance(fn, ast.FunctionDef) and fn.name == "run_b2"
            for node in ast.walk(fn)
        }
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            names = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for name in names:
                assert name.split(".")[0] not in {"evaluation", "scoring", "prepare"}
                if name.split(".")[0] in {
                    "ultralytics",
                    "src",
                    "torch",
                    "torchvision",
                    "cv2",
                }:
                    assert path.name == "runtime.py" and node in lazy
    assert "ultralytics" not in sys.modules
