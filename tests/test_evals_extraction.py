import pytest

from counselrag.evals.extraction import interval, score

KEY = [
    {"part": "dev", "case_id": "a", "by": ["x"]},
    {"part": "dev", "case_id": "b", "by": ["y", "z"]},
    {"part": "dev", "case_id": "c", "by": ["x"]},
]
OWNER = {"o-x": "x", "o-y": "y", "o-later": "q"}


def row(overruled: str, overruling: str, opinion_id: str, extractor: str = "rules-1") -> dict:
    return {
        "overruled": overruled, "overruling": overruling, "opinion_id": opinion_id,
        "extractor": extractor,
    }  # fmt: skip


def test_a_case_counts_only_with_the_right_overruling_decision():
    rows = [
        row("a", "x", "o-x"),  # said by the overruling opinion
        row("a", "x", "o-later", "small+1"),
        row("b", "z", "o-later", "small+1"),  # said by a later one
        row("c", "y", "o-y"),  # the wrong decision
        row("n", "x", "o-x"),  # not in the key
    ]
    result, to_judge = score(rows, KEY, OWNER)
    assert result["development cases found"]["right"] == 2
    assert result["of these, in the overruling opinion itself"] == 1
    assert result["pairs"] == {
        "in the key, found by model": 1,
        "in the key, found by rules and model": 1,
        "to judge, found by rules": 2,
    }
    assert to_judge == {("c", "y"), ("n", "x")}


def test_test_cases_cannot_be_scored():
    with pytest.raises(ValueError):
        score([], [{"part": "test", "case_id": "t", "by": ["x"]}], {})


def test_interval():
    assert interval(0, 0) == (0.0, 1.0)
    low, high = interval(80, 100)
    assert low == pytest.approx(0.711, abs=0.001) and high == pytest.approx(0.867, abs=0.001)
