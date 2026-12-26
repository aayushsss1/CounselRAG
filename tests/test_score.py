import json
import os

import pytest
from test_agent import ANSWER
from test_graph_store import OWN, load, write

from counselrag.evals.run import finished, read_questions, up_to_date
from counselrag.evals.score import Scorer, difference, mcnemar, rate
from counselrag.graph.tools import GraphTools

WANTED = {"answer": {"status": "overruled_in_part", "by": ["790 U.S. 5"], "years": [1930]}}


@pytest.fixture(scope="module")
def scorer(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    write(data, [OWN])
    return Scorer(GraphTools(load(data)).names)


@pytest.mark.parametrize(
    ("change", "result"),
    [
        ({}, "right"),
        ({"overruled_by": None}, "right"),
        ({"overruled_by_citation": "735 L. Ed. 2d 147"}, "right"),  # the same decision
        ({"overruled_by_citation": None}, "right"),
        ({"overruled_by_citation": "1 U.S. 1"}, "right"),  # caught by the citation check
        ({"overruled_by_citation": None, "overruled_by": "Beta"}, "wrong"),
        ({"overruled_by_citation": "795 U.S. 5", "overruled_by": "Omega v. Sigma"}, "wrong"),
        ({"overruled_by_citation": None, "overruled_by": None}, "wrong"),
        ({"year": 1931}, "wrong"),
        ({"year": None}, "wrong"),
        ({"status": "overruled"}, "wrong"),
        ({"status": "no_overruling_found"}, "wrong"),
        ({"status": "cannot_determine"}, "declined"),
    ],
)
def test_status_decision_and_year_must_all_be_right(scorer, change, result):
    assert scorer.score(WANTED, ANSWER | change)["result"] == result


def test_other_kinds_of_questions(scorer):
    none = {"answer": {"status": "no_overruling_found"}}
    unknown = {"answer": {"status": "cannot_determine"}}
    outcome = {"answer": {"outcome": "affirmed"}}
    assert scorer.score(none, ANSWER | {"status": "no_overruling_found"})["result"] == "right"
    assert scorer.score(none, ANSWER)["result"] == "wrong"
    assert scorer.score(unknown, ANSWER | {"status": "cannot_determine"})["result"] == "right"
    assert scorer.score(unknown, ANSWER)["result"] == "wrong"
    assert scorer.score(outcome, {"outcome": "affirmed"})["result"] == "right"
    assert scorer.score(outcome, {"outcome": "cannot_determine"})["result"] == "declined"
    assert scorer.score(outcome, None)["result"] == "no usable answer"


def test_any_one_of_several_overruling_decisions_will_do(scorer):
    both = {"status": "overruled_in_part", "by": ["795 U.S. 5", "790 U.S. 5"]}
    question = {"answer": both | {"years": [1940, 1930]}}
    assert scorer.score(question, ANSWER)["result"] == "right"
    assert scorer.score(question, ANSWER | {"year": 1940})["result"] == "wrong"
    unsure = WANTED | {"overruler_unsure": True}
    assert scorer.score(unsure, ANSWER | {"overruled_by_citation": None})["result"] == "right"


def test_citations_must_exist_and_must_have_been_read(scorer):
    answer = ANSWER | {"citations": ["790 U.S. 5", "770 U.S. 10", "763 U.S. 537", "740 U.S. 9"]}
    found = scorer.check_citations(answer, ["e"], ["see Gamma, 770 U. S. 10, 12"])
    assert [(x["exists"], x["read"]) for x in found] == [
        (True, True), (True, True), (True, False), (False, False)
    ]  # fmt: skip


def test_the_interval_is_wider_when_questions_belong_together():
    ids = [str(n) for n in range(80)]
    a, b = {i: int(i) % 4 != 0 for i in ids}, {i: int(i) % 2 == 0 for i in ids}
    mean, low, high = difference(a, b, {i: i for i in ids})
    assert mean == 0.25 and low < 0.25 < high
    _, wide_low, wide_high = difference(a, b, {i: str(int(i) % 4) for i in ids})
    assert wide_high - wide_low > high - low
    with pytest.raises(ValueError, match="same questions"):
        difference(a, {}, {})


def test_mcnemar_and_rates():
    a = {str(n): n < 9 for n in range(10)}
    b = {str(n): n == 9 for n in range(10)}
    assert mcnemar(a, b) == pytest.approx(2 * 11 / 1024)
    assert mcnemar(a, a) == 1
    assert rate([{"result": "right"}, {"result": "declined"}])["declined"] == 0.5


def test_a_run_goes_on_only_with_the_same_settings(tmp_path):
    file = tmp_path / "run.jsonl"
    assert finished(file, {}) == set()
    line = json.dumps({"id": "q1", "settings": {"model": "x"}}) + "\n"
    file.write_text(line + '{"id": "q2", "sett')
    assert finished(file, {"model": "x"}) == {"q1"} and file.read_text() == line
    with pytest.raises(SystemExit, match="other settings"):
        finished(file, {"model": "y"})


def test_a_graph_that_is_older_than_its_tables_is_refused(tmp_path):
    for n, name in enumerate(("cases.parquet", "benchmark.lbug", "overrulings.parquet")):
        (tmp_path / name).touch()
        os.utime(tmp_path / name, (n, n))
    with pytest.raises(SystemExit, match="older than its tables"):
        up_to_date(tmp_path)
    os.utime(tmp_path / "benchmark.lbug", (9, 9))
    assert up_to_date(tmp_path).name == "benchmark.lbug"


def test_test_questions_are_not_run_by_accident(tmp_path):
    file = tmp_path / "questions.jsonl"
    file.write_text('{"id": "q1", "part": "test"}\n')
    with pytest.raises(SystemExit, match="registered run"):
        read_questions(file, test=False)
    assert len(read_questions(file, test=True)) == 1
