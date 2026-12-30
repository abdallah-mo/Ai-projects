"""Small, hand-computable records shared by the synthetic tests."""

from ..evaluator import evaluate
from ..geometry import Box
from ..models import Dataset, Detection, GroundTruth

K = ("S1", 1)
K2 = ("S1", 2)
OTHER = ("S2", 1)
A = Box(0, 0, 10, 10)
B = Box(20, 0, 30, 10)
C = Box(5, 0, 15, 10)
D = Box(0, 0, 5, 10)
E = Box(0, 0, 7.5, 10)
F = Box(0, 0, 4.9, 10)
REGION = Box(0, 0, 20, 20)


def gt(box=A, label="car", tid=1, key=K):
    return GroundTruth(key, tid, label, box)


def pred(box=A, score=0.9, label="car", key=K):
    return Detection(key, label, score, box)


def score(targets, detections, keys=(K,)):
    return evaluate(Dataset(frozenset(keys), tuple(targets)), detections)
