import ast
from hashlib import sha256
from pathlib import Path

import pytest

from ..evaluator import evaluate
from ..geometry import Box
from ..loader import load_dataset
from ..matching import match_class
from ..models import Dataset
from .examples import K2, OTHER, A, B, E, K, gt, pred, score


def test_T66_unknown_frame():
    with pytest.raises(ValueError, match="unknown detection frame"):
        score([gt()], [pred(key=K2)])


def test_T67_end_to_end(load):
    data = load(
        objects=[
            (1, "car", (0, 0, 10, 10)),
            (2, "bus", (20, 0, 10, 10)),
            (3, "van", (40, 0, 10, 10)),
            (4, "others", (60, 0, 10, 10)),
        ]
    )
    result = evaluate(
        data, [pred(), pred(B, label="bus"), pred(Box(60, 0, 70, 10), label="truck")]
    )
    assert result.map50 == result.map50_95 == 1
    assert result.coverage["van"].fraction == 0
    assert result.coverage["others"].fraction == 1


def test_T68_repeatable():
    data = Dataset(frozenset([K]), (gt(),))
    predictions = [pred(B), pred(A)]
    assert evaluate(data, predictions) == evaluate(data, predictions)


def test_T69_no_mutation(sample):
    path, directory = sample()

    def hashes():
        return {p.name: sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}

    before = hashes()
    data = load_dataset(path, directory)
    predictions = [pred(Box(-1, 0, 10, 10)), pred(B)]
    snapshot = repr((data, predictions))
    assert evaluate(data, predictions).clipped_detections == 1
    assert snapshot == repr((data, predictions))
    assert before == hashes()


def test_T70_standard_library_only():
    import sys

    for path in Path(__file__).parents[1].glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level <= 1, path
                names = [] if node.level else [node.module]
            else:
                continue
            assert all(
                name.split(".")[0] in sys.stdlib_module_names for name in names
            ), path


def test_T71_threshold_independence():
    targets, predictions = [gt()], [pred(E)]
    outcomes = [
        match_class(targets, predictions, "car", t)[0].tp for t in (0.5, 0.8, 0.5)
    ]
    assert outcomes == [True, False, True]


def test_T72_frame_subset_equivalence():
    # Retain two sequences sharing frame number 1; exclude another frame of S1.
    kept = (gt(), gt(B, "bus", key=OTHER), gt(B, "van", 2))
    extra = (gt(Box(-1, 0, 10, 10), key=K2), gt(A, "others", 2, K2))
    data = Dataset(frozenset([K, K2, OTHER]), kept + extra)
    only = Dataset(frozenset([K, OTHER]), kept)
    inside = [pred(B), pred(), pred(B, label="bus", key=OTHER)]
    outside = [pred(Box(-2, 0, 10, 10), 1, "bus", K2)]
    subset = evaluate(data, outside + inside, frame_keys=[K, OTHER])
    assert subset == evaluate(only, inside)
    assert subset != evaluate(data, outside + inside)
    assert subset.frames == 2
    assert subset.clipped_targets == subset.clipped_detections == 0
    assert subset.unmatched_overlapping_van_or_others == 1


def test_T76_invalid_inputs():
    for value in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="confidence"):
            pred(score=value)
    with pytest.raises(ValueError, match="unsupported prediction"):
        pred(label="van")
    with pytest.raises(ValueError, match="unknown subset"):
        evaluate(Dataset(frozenset([K]), ()), [], frame_keys=[K2])
