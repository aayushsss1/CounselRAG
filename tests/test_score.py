import io
import json
import os
from datetime import date

import pytest
from test_agent import ANSWER
from test_graph_store import OWN, load, write

from counselrag.agent.loop import Run
from counselrag.evals.report import compare, summary
from counselrag.evals.run import ask_all, fingerprints, finished, read_questions, up_to_date
from counselrag.evals.score import Scorer, difference, mcnemar, rate
from counselrag.graph.tools import GraphTools

WANTED = {
    "cite": "763 U.S. 537",
    "answer": {"status": "overruled_in_part", "by": ["790 U.S. 5"], "years": [1930]},
}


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
        ({"status": "overruled"}, "right"),  # whole or part is scored apart
        ({"overruled_by_citation": "790 U.S. 5, 735 L. Ed. 2d 147"}, "right"),
        ({"overruled_by_citation": "790 U.S. 5, 9 L. Ed. 99"}, "right"),  # nobody knows the second
        ({"overruled_by_citation": "790 U.S. 5; 795 U.S. 5"}, "wrong"),  # two decisions
        ({"overruled_by_citation": "795 U.S. 5"}, "right"),  # caught by the citation check
        ({"overruled_by_citation": "790 U.S. 5 (1930), overruling 763 U.S. 537 (1900)"}, "right"),
        ({"overruled_by": "Beta v. Alpha; Omega v. Sigma"}, "wrong"),
        ({"overruled_by": "Omega v. Sigma and Beta v. Alpha"}, "wrong"),
        ({"overruled_by": "Beta v. Alpha, overruling Alpha v. Beta"}, "right"),
        ({"overruled_by": "Beta v. Alpha, which overruled Alpha, Plaintiff, v. Beta"}, "right"),
        ({"overruled_by": "Beta v. Alpha and Tau, and Zeta v. Kappa"}, "right"),  # no such case
        (
            {"overruled_by": "Beta v. Alpha (overruling Alpha v. Beta)"}
            | {"overruled_by_citation": None},
            "right",
        ),
        ({"overruled_by_citation": "None", "overruled_by": "Beta v. Alpha"}, "right"),
        ({"overruled_by_citation": None, "overruled_by": "Beta v. Alpha, 790 U.S. 5"}, "right"),
        ({"status": "no_overruling_found"}, "wrong"),
        ({"status": "cannot_determine"}, "declined"),
    ],
)
def test_status_decision_and_year_must_all_be_right(scorer, change, result):
    assert scorer.score(WANTED, ANSWER | change)["result"] == result


def test_the_scope_is_told_apart(scorer):
    assert scorer.score(WANTED, ANSWER)["scope"] is True
    assert scorer.score(WANTED, ANSWER | {"status": "overruled"})["scope"] is False


def test_short_names_of_agencies_and_the_united_states(tmp_path):
    cases = [
        ("a", "OMEGA v. NATIONAL LABOR RELATIONS BOARD", date(1940, 1, 1), True, ["795 US 5"], 1),
        ("b", "UNITED STATES v. SIGMA", date(1950, 1, 1), True, ["798 US 5"], 2),
    ]
    write(
        tmp_path, cases=cases, opinions=[("b/0", "b", "majority", "Iota")], cites=[("b/0", "a", 1)]
    )
    scorer = Scorer(GraphTools(load(tmp_path)).names)
    for cite, year, name in (
        ("795 U.S. 5", 1940, "Omega v. NLRB"),
        ("798 U.S. 5", 1950, "U.S. v. Sigma"),
    ):
        question = {"answer": {"status": "overruled", "by": [cite], "years": [year]}}
        answer = {"status": "overruled", "overruled_by": name, "year": year}
        assert scorer.score(question, answer)["result"] == "right", name


def test_other_kinds_of_questions(scorer):
    none = {"answer": {"status": "no_overruling_found"}}
    unknown = {"answer": {"status": "cannot_determine"}}
    outcome = {"answer": {"outcome": "affirmed"}}
    nothing = {"overruled_by": None, "overruled_by_citation": None, "year": None}
    no = ANSWER | nothing | {"status": "no_overruling_found"}
    assert scorer.score(none, no)["result"] == "right"
    for nobody in ("None", "none found", "N/A"):
        assert scorer.score(none, no | {"overruled_by": nobody})["result"] == "right"
    # It contradicts itself.
    assert scorer.score(none, ANSWER | {"status": "no_overruling_found"})["result"] == "wrong"
    assert scorer.score(none, ANSWER)["result"] == "wrong"
    assert scorer.score(unknown, no | {"status": "cannot_determine"})["result"] == "right"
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
    # A real page under an invented name is not that decision.
    [invented] = scorer.check_citations({"citations": ["Tau v. Zeta, 790 U.S. 5"]}, ["e"], [])
    assert not invented["exists"]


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
    assert finished(file, {}) == (set(), set())
    line = json.dumps({"id": "q1", "settings": {"model": "x"}}) + "\n"
    file.write_text(line + '{"id": "q2", "sett')
    assert finished(file, {"model": "x"}) == ({"q1"}, set()) and file.read_text() == line
    file.write_text(line + json.dumps({"id": "q\u2028", "settings": {"model": "x"}}) + "\n")
    file.write_text(file.read_text().replace("\\u2028", "\u2028"))  # not the end of a line
    assert finished(file, {"model": "x"}) == ({"q1", "q\u2028"}, set())
    with pytest.raises(SystemExit, match="another model"):
        finished(file, {"model": "y"})
    failed = {"id": "q2", "settings": {"model": "x"}, "error": "gone"}
    file.write_text(json.dumps(failed) + "\n" + line)
    assert finished(file, {"model": "x"}) == ({"q1"}, {"q2"}) and file.read_text() == line
    assert [x.name for x in tmp_path.iterdir()] == ["run.jsonl"]


def test_a_server_that_is_gone_stops_the_run():
    out = io.StringIO()
    replies = iter([Run({}), Run(None, error="slow"), Run({}), *[Run(None, error="gone")] * 9])
    with pytest.raises(SystemExit, match="3 questions in a row: gone"):
        ask_all([{"id": f"q{n}"} for n in range(12)], lambda _: next(replies), {}, out)
    assert len(out.getvalue().splitlines()) == 6
    replies = iter([Run({}), Run(None, error="slow"), Run({})])
    assert ask_all([{"id": "a"}, {"id": "b"}, {"id": "c"}], lambda _: next(replies), {}, out) == 1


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


def test_settings_change_with_the_questions_and_the_graph(tmp_path):
    (tmp_path / "graph").mkdir()
    for name in ("cases", "cites", "overrulings"):
        (tmp_path / "graph" / f"{name}.parquet").write_text(name)
    questions = tmp_path / "questions.jsonl"
    questions.write_text("{}")
    for name in ("keywords", "vectors/small", "vectors/other"):
        (tmp_path / "passages" / name).mkdir(parents=True)
        (tmp_path / "passages" / name / "made_from.json").write_text(name)
    first = fingerprints(tmp_path, questions, "graph", "small")
    assert first == fingerprints(tmp_path, questions, "text", "small")
    (tmp_path / "graph" / "cites.parquet").write_text("new")
    (tmp_path / "passages/vectors/other/made_from.json").write_text("new")  # not used here
    second = fingerprints(tmp_path, questions, "graph", "small")
    assert [k for k in first if first[k] != second[k]] == ["graph"]
    assert "graph" not in fingerprints(tmp_path, questions, "closed", "small")


def test_the_report_leaves_out_what_the_main_score_leaves_out(scorer):
    def question(n, **more):
        base = {"id": f"q{n}", "type": "overruling", "paired": True, "label": "overruled"}
        return base | {"group": f"g{n}"} | WANTED | more

    def record(q, answer):
        replies = [{"seconds": 2.0, "read": 9}]
        found = {"answer": answer, "steps": [], "case_ids": ["e"], "calls": 1, "characters": 5}
        return {"id": q["id"], "replies": replies, "error": "", **found}

    listed = [question(1), question(2), question(3, label="contested"), question(4, paired=False)]
    questions = {q["id"]: q for q in listed}
    good = [record(q, ANSWER) for q in listed]
    bad = [record(q, None) for q in listed]
    told = summary(good, questions, scorer)
    assert told["questions"]["main score"]["n"] == 2 and told["questions"]["overruling"]["n"] == 4
    assert told["citations"] == {"given": 4, "exist": 4, "were read": 4}
    assert summary(bad, questions, scorer)["cost"]["without a usable answer"] == 4
    assert summary([], questions, scorer) == {"answered": "0 of 4"}
    assert told["answered"] == "4 of 4"
    against = compare(good, bad[:1], questions, scorer)
    assert (against["questions"], against["difference"]) == (1, 1.0)
    assert compare(good, [], questions, scorer) == {"questions": 0}
    lost = [x | {"answer": None, "error": "gone"} for x in good[:1]] + good[1:]
    against = compare(good, lost, questions, scorer)
    assert against["no reply from the server, counted as not right"] == [0, 1]
    assert against["right"] == [2, 1]
