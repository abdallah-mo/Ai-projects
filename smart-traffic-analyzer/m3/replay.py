"""Read-only arithmetic replay of the published M3-Lite run. No model or dataset access."""

import argparse
import json
import math
import struct
from bisect import bisect_left
from hashlib import sha256
from pathlib import Path

from . import paths, timing

SCORE_SEAL = "0b0222b0efc00eed1cf243b10baf149611cbb7836efff57ba8fa68fba85936ae"
TIMING_RECORD = "96c59e6c7fd420d37a68beab3844a7c03b421964d323977ea1c957b5e67bb372"
LISTS = {
    "full": "d3ac7af309dfc605a31bb511a44b3455f07f8909286b53e3213ddd7b06586c0c",
    "sample": "7419c3c53676390dc69238de9e9fb363dc6bd9a1b609ce8b6be961b7be940b9f",
    "warmup": "9d81294f15c0ded4963d1604df91f81ac941065a26429037a19bdc77e327204d",
}
POLICIES = ("primary", "strict_boundary", "detections_only", "off")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(file, expected):
    data = file.read_bytes()
    require(sha256(data).hexdigest() == expected, f"SHA-256 mismatch: {file.name}")
    return data


def plan():
    result = {}
    for name, frames in paths.split(paths.expected_frames()).items():
        digest = sha256(paths.encode(frames)).hexdigest()
        require(digest == LISTS[name], f"selection changed: {name}")
        result[name] = {"frames": len(frames), "sha256": digest}
    return result


def average_precision(indices, support):
    """Indices are zero-based TP ranks. Interpolate using the best precision at or above recall."""
    require(0 < support and len(indices) <= support, "invalid support")
    require(all(a < b for a, b in zip(indices, indices[1:])), "unordered TP ranks")
    envelope = [k / (index + 1) for k, index in enumerate(indices, 1)]
    envelope.append(0.0)
    for i in range(len(indices) - 1, -1, -1):
        envelope[i] = max(envelope[i], envelope[i + 1])
    return (
        math.fsum(
            envelope[min(len(indices), max(1, (j * support + 99) // 100) - 1)]
            for j in range(101)
        )
        / 101
    )


def scores(root):
    hashes = json.loads(pinned(root / "seal.json", SCORE_SEAL))["sha256"]

    def read(name):
        return pinned(root / "scores" / name, hashes["scores/" + name])

    results = json.loads(read("results.json"))
    index = json.loads(read("rank_index.json"))
    payload = read("tp_positions.u32")
    require(len(index) == 80, "expected 80 rank vectors")
    vectors = iter(index)
    offset = 0
    output = {}
    for policy in POLICIES:
        variant = results["variants"][policy]
        classes = {}
        for label in ("car", "bus"):
            saved = variant["classes"][label]
            support = saved["support"]
            values = {}
            for step in range(50, 96, 5):
                row = next(vectors)
                require(
                    (row["label"], row["threshold"], row["support"], row["offset"])
                    == (label, step / 100, support, offset),
                    "rank index mismatch",
                )
                end = offset + row["size"]
                indices = [k for k, in struct.iter_unpack("<I", payload[offset:end])]
                offset = end
                values[str(step / 100)] = average_precision(indices, support)
                if step == 50:
                    n = row["operating"]
                    tp = bisect_left(indices, n)
                    point = dict(
                        tp=tp,
                        fp=n - tp,
                        fn=support - tp,
                        precision=tp / n,
                        recall=tp / support,
                    )
                    require(point == saved["operating"], "operating point mismatch")
            ap = dict(ap50=values["0.5"], ap50_95=math.fsum(values.values()) / 10)
            require(
                values == saved["ap_by_iou"]
                and all(saved[k] == v for k, v in ap.items()),
                "AP mismatch",
            )
            classes[label] = dict(support=support, **ap, **point)
        means = {
            "m" + k: math.fsum(c[k] for c in classes.values()) / 2
            for k in ("ap50", "ap50_95")
        }
        require(all(variant[k] == v for k, v in means.items()), "mAP mismatch")
        tp, fp, fn = (sum(c[k] for c in classes.values()) for k in ("tp", "fp", "fn"))
        output[policy] = dict(
            **means, precision=tp / (tp + fp), recall=tp / (tp + fn), classes=classes
        )
    require(offset == len(payload), "rank payload length mismatch")
    return dict(frames_at_cap=results["frames_at_cap"], variants=output)


def repeat(rows, sample, loop_ns):
    require(
        [(r["sequence"], r["frame_num"]) for r in rows] == [f.key for f in sample],
        "frame order",
    )
    for row in rows:
        decode, detector, total = (
            round(row[k] * 1e6) for k in ("decode", "detector", "end_to_end")
        )
        require(
            decode > 0 and detector > 0 and decode + detector == total,
            "invalid wall times",
        )
    require(
        0 < sum(round(r["end_to_end"] * 1e6) for r in rows) <= loop_ns,
        "invalid loop duration",
    )
    return timing.summarize(rows), len(rows) * 1e9 / loop_ns


def timings(record_path, run):
    record = json.loads(pinned(record_path, TIMING_RECORD))
    sample = paths.split(paths.expected_frames())["sample"]
    loops = []
    repeats = []
    for i, saved in zip(timing.REPEATS, record["results"], strict=True):
        # Original hashes use Windows separators. Never open paths supplied by the record.
        key = f"timing/{i}/milliseconds.jsonl"
        raw = pinned(run / key, record["hashes"][key.replace("/", "\\")])
        receipt = json.loads(
            pinned(run / f"runtime-{i}/receipt.json", saved["receipt_sha256"])
        )
        require(
            receipt["ordered_opens"] == 220 and saved["repeat"] == i, "repeat mismatch"
        )
        loops.append(receipt["loop_ns"])
        summary, rate = repeat(
            list(map(json.loads, raw.splitlines())), sample, loops[-1]
        )
        require(
            summary == saved["summary"]
            and math.isclose(rate, saved["actual_fps"], rel_tol=1e-12),
            "timing summary mismatch",
        )
        repeats.append(
            dict(
                repeat=i,
                summary=summary,
                actual_fps=rate,
                loop_seconds=loops[-1] / 1e9,
                process_peak_bytes=saved["process_peak"],
                system_peak_bytes=saved["system_peak"],
            )
        )
    return dict(repeats=repeats, actual_fps=len(sample) * len(loops) * 1e9 / sum(loops))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "plan", help="check frozen path selection without reading any data"
    )
    commands.add_parser(
        "scores", help="recompute S5 metrics from saved ranks"
    ).add_argument("root", type=Path)
    timer = commands.add_parser("timing", help="recompute CPU latency and throughput")
    timer.add_argument("record", type=Path, help="verified.json")
    timer.add_argument("run", type=Path, help="series directory")
    args = parser.parse_args()
    try:
        result = plan()
        if args.command == "scores":
            result = scores(args.root)
        elif args.command == "timing":
            result = timings(args.record, args.run)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
