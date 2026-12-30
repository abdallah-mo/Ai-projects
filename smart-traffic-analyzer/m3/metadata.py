"""Run provenance, atomic checkpoints and resource accounting."""

import json
import os
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from .paths import regular

CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
MAX_DET = 300
RAM_BUDGET = 8_000_000_000
SEED = 0


def settings(purpose: str) -> dict:
    return dict(
        device="cpu",
        batch=1,
        imgsz=640,
        rect=True,
        iou=0.7,
        max_det=MAX_DET,
        conf=0.4 if purpose == "timing" else 0.001,
        classes=list(CLASSES),
        agnostic_nms=False,
        augment=False,
        quantize=None,
        verbose=False,
        save=False,
        save_txt=False,
        save_crop=False,
        show=False,
    )


def digest(path: Path) -> str:
    result = sha256()
    with regular(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def line(obj: dict) -> bytes:
    return (
        json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def fingerprint(obj: dict) -> str:
    return sha256(line(obj)).hexdigest()


def load_json(path: Path) -> dict:
    obj = json.loads(regular(path).read_bytes())
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object: {path}")
    return obj


def save_json(path: Path, obj: dict) -> None:
    data = line(obj)
    # One writer per stage. A killed writer leaves a known unpublished file.
    pending = path.with_name(f".{path.name}.pending")
    if pending.exists():
        regular(pending).unlink()
    with pending.open("xb") as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(pending, path)


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def identity(run: Path, purpose: str, inputs: dict, environment: dict) -> dict:
    package = Path(__file__).resolve().parent
    modules = (
        "__init__",
        "metadata",
        "paths",
        "storage",
        "isolation",
        "workers",
        "runtime",
        "timing",
    )
    code = {name: digest(package / f"{name}.py") for name in modules}
    return {
        "run_id": run.name,
        "purpose": purpose,
        "inputs_sha256": inputs,
        "code_sha256": fingerprint(code),
        "requested": settings(purpose),
        "seed": SEED,
        "environment": environment,
    }


def sealed(directory: Path) -> dict:
    path = directory / "metadata.json"
    if load_json(directory / "seal.json") != {"metadata_sha256": digest(path)}:
        raise ValueError("metadata seal mismatch")
    data = load_json(path)
    if (
        data["status"] != "complete"
        or fingerprint(data["config"]) != data["config_sha256"]
    ):
        raise ValueError("incomplete or inconsistent metadata")
    return data


class Resources:
    """Call between frames and scoring passes, outside the detector clock."""

    def __init__(self, psutil=None):
        if psutil is None:
            import psutil

        self.psutil = psutil
        self.process = psutil.Process()
        self.peaks = {
            "method": "psutil: peak_wset (RSS fallback), system total minus available; "
            "sampled between frames, or between sequences and policies in scoring",
            "budget_bytes": RAM_BUDGET,
            "process_bytes": 0,
            "system_bytes": 0,
            "cpu_min_mhz": None,
            "cpu_max_mhz": None,
        }

    def __call__(self):
        memory = self.process.memory_info()
        system = self.psutil.virtual_memory()
        process = getattr(memory, "peak_wset", memory.rss)
        self.peaks["process_bytes"] = max(self.peaks["process_bytes"], process)
        self.peaks["system_bytes"] = max(
            self.peaks["system_bytes"], system.total - system.available
        )
        if max(self.peaks["process_bytes"], self.peaks["system_bytes"]) > RAM_BUDGET:
            raise MemoryError("8 GB RAM budget exceeded")
        try:
            frequency = self.psutil.cpu_freq()
        except (AttributeError, OSError, NotImplementedError):
            frequency = None
        if frequency and frequency.current > 0:
            mhz = frequency.current
            self.peaks["cpu_min_mhz"] = min(self.peaks["cpu_min_mhz"] or mhz, mhz)
            self.peaks["cpu_max_mhz"] = max(self.peaks["cpu_max_mhz"] or mhz, mhz)
        return self.peaks.copy()


class RunLog:
    """Bind every sequence to the same configuration, including on restart."""

    def __init__(self, directory: Path, config: dict, worker):
        self.directory = directory
        self.path = directory / "metadata.json"
        self.worker = worker
        self.tracker = None
        self.id = fingerprint(config)
        directory.mkdir(parents=True, exist_ok=True)
        if directory.resolve() != directory:
            raise ValueError("redirected run directory")
        if (directory / "seal.json").exists():
            raise FileExistsError("run already sealed")
        for name in (".metadata.json.pending", ".seal.json.pending"):
            if (directory / name).exists():
                regular(directory / name).unlink()
        if self.path.exists():
            self.data = load_json(self.path)
            if self.data["config_sha256"] != self.id or self.data["config"] != config:
                raise ValueError("resume configuration mismatch")
            self.data["retries"] += 1
        else:
            if any(directory.iterdir()):
                raise ValueError("cannot resume without metadata")
            self.data = {
                "config": config,
                "config_sha256": self.id,
                "start_utc": utc(),
                "attempts": [],
                "retries": 0,
                "sequences": {},
                "resolved": None,
            }
        self.attempt = {
            "start_utc": utc(),
            "pid": os.getpid(),
            "python": sys.version,
            "conditions": worker.conditions,
            "startup_s": worker.startup_s,
            "warnings": worker.warnings,
            "resource_peaks": {},
        }
        self.data["attempts"].append(self.attempt)
        self.data.update(status="running", end_utc=None)
        self.checkpoint()

    def observe(self):
        resolved = self.worker.inspect()
        if self.data["resolved"] is None:
            self.data["resolved"] = resolved
            self.checkpoint()
        elif self.data["resolved"] != resolved:
            raise ValueError("resolved inference settings changed")
        self.attempt["resource_peaks"] = self.worker.resources()

    def set_tracker(self, tracker):
        self.tracker = tracker
        if "degenerate" not in self.data:
            self.data["degenerate"] = tracker.snapshot()
        self.attempt["degenerate"] = tracker.snapshot()

    def sync_degenerate(self):
        if self.tracker is not None:
            snapshot = self.tracker.snapshot()
            self.attempt["degenerate"] = snapshot
            self.data["degenerate"] = snapshot

    def checkpoint(self):
        save_json(self.path, self.data)

    def finish(self):
        self.worker.verify_weights()
        self.sync_degenerate()
        self.attempt["resource_peaks"] = self.worker.resources()
        self.attempt["end_utc"] = utc()
        self.data.update(status="complete", end_utc=utc())
        self.checkpoint()
        save_json(self.directory / "seal.json", {"metadata_sha256": digest(self.path)})

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.attempt.update(end_utc=utc(), failure=str(exc))
            if self.tracker is not None:
                stop_reason = getattr(exc, "reason", None)
                summary = getattr(exc, "summary", None)
                if isinstance(stop_reason, str) and isinstance(summary, dict):
                    self.attempt["stop_reason"] = stop_reason
                    self.attempt["degenerate"] = summary
                    self.data["degenerate"] = summary
                else:
                    snapshot = self.tracker.snapshot()
                    self.attempt["degenerate"] = snapshot
                    if snapshot["total_saved"] > 0 or "degenerate" not in self.data:
                        self.data["degenerate"] = snapshot
            self.data["status"] = "interrupted"
            self.checkpoint()
