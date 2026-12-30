"""Path-only worker inputs. No manifest parser or annotation dependencies."""

import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

# PROJECT_HANDOFF.md, selected M1 directories and consecutive frame counts.
SEQUENCES = {
    "MVI_39311": (65, 1505),
    "MVI_39371": (67, 1390),
    "MVI_40701": (71, 1130),
    "MVI_40711": (72, 1030),
    "MVI_40761": (77, 2030),
    "MVI_40775": (84, 975),
    "MVI_40863": (92, 1670),
    "MVI_40903": (98, 1060),
}
PER_SEQUENCE = 25
WARMUP = 20
INPUTS = {"pilot": ("sample",), "full": ("full",), "timing": ("warmup", "sample")}


def external(run: Path) -> Path:
    root = run.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("M3 outputs must be outside the repository")
    return root


def regular(path: Path) -> Path:
    """Reject links, junction redirections and hard-link aliases before reading."""
    if (
        path.resolve(strict=True) != path
        or not path.is_file()
        or path.stat().st_nlink != 1
    ):
        raise ValueError(f"not a unique regular file: {path}")
    return path


@dataclass(frozen=True, order=True, slots=True)
class Frame:
    sequence: str
    frame_num: int

    def __post_init__(self):
        if self.sequence not in SEQUENCES or type(self.frame_num) is not int:
            raise ValueError("invalid sequence or frame number")
        if not 1 <= self.frame_num <= SEQUENCES[self.sequence][1]:
            raise ValueError("frame outside the approved sequence")

    @property
    def key(self) -> tuple[str, int]:
        return self.sequence, self.frame_num

    @property
    def relative_path(self) -> str:
        index = SEQUENCES[self.sequence][0]
        return f"images/detrac_{index}_{self.sequence}/img{self.frame_num:05d}.jpg"

    @classmethod
    def parse(cls, text: str) -> "Frame":
        match = re.fullmatch(
            r"images/detrac_[0-9]+_(MVI_[0-9]+)/img([0-9]{5})\.jpg", text
        )
        if not match:
            raise ValueError(f"invalid relative_path: {text!r}")
        frame = cls(match[1], int(match[2]))
        if text != frame.relative_path:
            raise ValueError("unexpected image directory")
        return frame

    def local(self, m1: Path) -> Path:
        return regular(m1.resolve(strict=True) / self.relative_path)


def sample_positions(length: int) -> tuple[int, ...]:
    if length < PER_SEQUENCE:
        raise ValueError("sequence too short for unique sample")
    # Exact floor((j + 0.5) * length / 25), zero based.
    return tuple(
        (2 * j + 1) * length // (2 * PER_SEQUENCE) for j in range(PER_SEQUENCE)
    )


def expected_frames() -> tuple[Frame, ...]:
    return tuple(
        Frame(seq, n)
        for seq, (_, length) in sorted(SEQUENCES.items())
        for n in range(1, length + 1)
    )


def split(full: tuple[Frame, ...]) -> dict[str, tuple[Frame, ...]]:
    if full != expected_frames():
        raise ValueError("expected each approved frame exactly once, in order")
    sample = []
    start = 0
    for _, length in (SEQUENCES[s] for s in sorted(SEQUENCES)):
        sample.extend(full[start + position] for position in sample_positions(length))
        start += length
    chosen = set(sample)
    warmup = tuple(f for f in full if f not in chosen)[:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError("insufficient unused warm-up frames")
    return {"full": full, "sample": tuple(sample), "warmup": warmup}


def encode(frames: tuple[Frame, ...]) -> bytes:
    return "".join(f.relative_path + "\n" for f in frames).encode("ascii")


def read_inputs(run: Path, purpose: str):
    """Check hashes independently of writable sidecars, then use the supplied paths."""
    expected = split(expected_frames())
    lists, hashes = {}, {}
    for name in INPUTS[purpose]:
        raw = regular(external(run) / "inputs" / f"{name}.txt").read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        if hashes[name] != sha256(encode(expected[name])).hexdigest():
            raise ValueError(f"frozen {name} path list mismatch")
        lists[name] = tuple(
            Frame.parse(line) for line in raw.decode("ascii").splitlines()
        )
    return lists, hashes
