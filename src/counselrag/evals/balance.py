"""Check that nobody can tell overruled cases from controls by looking at metadata.

The design allows a simple classifier at most 55% accuracy, where 50% is guessing. The
classifier is plain logistic regression, tested on groups it has not seen.
"""

import math
import random
import re
from collections.abc import Sequence

LIMIT = 0.55


def features(
    name: str,
    year: int,
    issue_area: str,
    dissent_votes: int,
    opinions: int,
    length: int,
    cited_before: int,
    cited: int,
) -> list[float]:
    upper = name.upper()
    return [
        year / 100,
        dissent_votes,
        opinions,
        math.log1p(length),
        math.log1p(cited_before),
        math.log1p(cited),
        *(float(issue_area == str(code)) for code in range(1, 15)),
        float("UNITED STATES" in upper),
        float(bool(re.search(r"\bCO\b|\bCORP|\bINC|COMPANY|RAIL", upper))),
        float(bool(re.search(r"EX PARTE|IN RE|MATTER OF", upper))),
        len(name) / 50,
    ]


def accuracy(
    rows: Sequence[tuple[list[float], bool, str]], folds: int = 10, seed: int = 0
) -> float:
    """Share of cases classified correctly when their whole group was left out of training."""
    groups = sorted({group for _, _, group in rows})
    random.Random(seed).shuffle(groups)
    fold = {group: i % folds for i, group in enumerate(groups)}
    right = 0
    for i in range(folds):
        train = [(x, y) for x, y, group in rows if fold[group] != i]
        test = [(x, y) for x, y, group in rows if fold[group] == i]
        predict = _fit(train)
        right += sum(predict(x) == y for x, y in test)
    return right / len(rows)


def _fit(train: list[tuple[list[float], bool]], steps: int = 150, rate: float = 0.5):
    width = len(train[0][0])
    mean = [sum(x[k] for x, _ in train) / len(train) for k in range(width)]
    spread = [
        math.sqrt(sum((x[k] - mean[k]) ** 2 for x, _ in train) / len(train)) or 1.0
        for k in range(width)
    ]

    def scale(x: list[float]) -> list[float]:
        return [(value - m) / s for value, m, s in zip(x, mean, spread, strict=True)]

    data = [(scale(x), float(y)) for x, y in train]
    weights, bias = [0.0] * width, 0.0
    for _ in range(steps):
        slope, shift = [0.0] * width, 0.0
        for x, y in data:
            z = bias + sum(w * v for w, v in zip(weights, x, strict=True))
            error = 1 / (1 + math.exp(-max(-30.0, min(30.0, z)))) - y
            shift += error
            for k, value in enumerate(x):
                slope[k] += error * value
        weights = [
            w - rate * (g / len(data) + 0.01 * w) for w, g in zip(weights, slope, strict=True)
        ]
        bias -= rate * shift / len(data)
    return lambda x: bias + sum(w * v for w, v in zip(weights, scale(x), strict=True)) > 0
