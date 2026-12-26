import json
import random
from collections import Counter
from datetime import date

import pytest

from counselrag.evals import questions as q
from counselrag.evals.descriptions import best, usable


def overruled(n, in_part=False, year=None, lag=10):
    year = year or 1900 + n % 60
    return {"cite": f"{800 + n} U.S. 1", "name": f"Old{n} v. Case", "year": year,
            "label": "overruled", "by": [f"{800 + n} U.S. 999"], "by_names": [f"New{n} v. Case"],
            "by_years": [year + lag], "in_part": in_part, "group": f"g{n}", "part": "test",
            "paired": True}  # fmt: skip


def control(n, year=None):
    year = year or 1900 + n % 60
    return {"cite": f"{800 + n} U.S. 500", "name": f"Good{n} v. Case", "year": year,
            "label": "control", "matched_to": f"{800 + n} U.S. 1", "group": f"g{n}",
            "part": "test"}  # fmt: skip


KEY = [x for n in range(80) for x in (overruled(n, lag=3 + 7 * (n % 9)), control(n))]
DECIDED = {c["by"][0]: date(c["by_years"][0], 6, 1) for c in KEY if "by" in c}


def shares(questions, feature):
    """How well the best single rule on a feature does, as a share of all questions."""
    seen = {}
    for x in questions:
        seen.setdefault(feature(x), Counter())[x["answer"]["status"] == q.NO] += 1
    return sum(max(c.values()) for c in seen.values()) / len(questions)


def test_a_pair_is_described_only_if_both_of_its_cases_can_be():
    key = [overruled(1), control(1), overruled(2), control(2)]
    notes = {"801 U.S. 1": "holding that one", "801 U.S. 500": "holding that two",
             "802 U.S. 1": "holding that three"}  # fmt: skip
    found = q.main_questions(key, notes)
    assert [x["form"] for x in found] == ["described", "described", "named", "named"]
    assert "Old1" not in found[0]["question"] and "holding that one" in found[0]["question"]
    old, good = (x["question"] for x in found[2:])
    assert old.replace("Old2 v. Case, 802 U.S. 1 ", "") == good.replace(
        "Good2 v. Case, 802 U.S. 500 ", ""
    )


def test_neither_the_date_nor_the_time_gone_by_gives_the_answer_away():
    found = q.dated_questions(KEY, DECIDED, 40, random.Random(1))
    assert len(found) == 40
    year = {c["cite"]: c["year"] for c in KEY}
    for x in found:
        late = date.fromisoformat(x["as_of"]) > DECIDED[x["cite"].replace(" 1", " 999")]
        assert x["answer"]["status"] == ("overruled" if late else q.NO)
    gaps = [(int(x["as_of"][:4]) - year[x["cite"]], x["answer"]["status"]) for x in found]
    before = sorted(gap for gap, status in gaps if status == q.NO)
    assert before == sorted(gap for gap, status in gaps if status != q.NO)


def test_cases_with_an_unsure_overruler_are_not_dated():
    key = [{**c, "overruler_unsure": True} for c in KEY]
    with pytest.raises(ValueError):
        q.dated_questions(key, DECIDED, 2, random.Random(1))


def test_the_wording_of_a_premise_question_does_not_give_the_answer_away():
    found = q.premise_questions(KEY, 40, random.Random(2))
    assert len(found) == 40
    assert shares(found, lambda x: "Is that correct" in x["question"]) == 0.5
    for x in found:
        if "Is that correct" in x["question"]:
            right = [by for by in x["answer"].get("by", ()) if by in x["question"]]
            assert bool(right) == x["premise"]


def test_unanswerable_questions_use_no_real_case_or_a_date_after_the_collection():
    rows = [(f"{a} v. {b}", 1900 + 10 * d, ["801 U. S. 7", "830 U.S. 900"])
            for d in range(6) for a, b in (("Miller", "Stone"), ("Carter", "Hayes"))]  # fmt: skip
    rows += [("Old v. New", 1900, [f"{800 + n} U.S. 990"]) for n in range(80)]
    real = q.RealCases(rows)
    found = q.unanswerable(KEY, real, 40, random.Random(3))
    assert {x["answer"]["status"] for x in found} == {q.UNKNOWN}
    assert Counter(x["missing"] for x in found) == {"date": 20, "case": 20}
    for x in found:
        assert (x["as_of"] > str(q.AS_OF)) == ("Good" in x["question"])
        if x["missing"] == "case":
            assert "Miller v. Stone" not in x["question"] and x["cite"] not in real.cites


def test_outcomes_are_even_in_every_decade():
    names = ("2", "3", "5", "6")
    cases = [{**control(n, 1900 + 10 * (n % 3)), "case_id": str(n)} for n in range(120)]
    codes = {str(n): names[n // 3 % 4] for n in range(120)}
    found = q.outcome_questions(cases, codes, 40, random.Random(5))
    assert shares_of(found) == {10}
    year = {c["cite"]: c["year"] for c in cases}
    decades = Counter((year[x["cite"]], x["answer"]["outcome"]) for x in found)
    assert all(
        len({decades[d, a] for a in set(q.OUTCOMES.values())}) == 1 for d in (1900, 1910, 1920)
    )


def shares_of(found):
    return set(Counter(x["answer"]["outcome"] for x in found).values())


def test_telltale_words_are_noticed():
    fair = [{"question": f"Was case {n} overruled?", "group": f"g{n}",
             "answer": {"status": q.NO if n % 2 else "overruled"}} for n in range(200)]  # fmt: skip
    told = [{**x, "question": x["question"] + ("’" if x["answer"]["status"] == q.NO else "'")}
            for x in fair]  # fmt: skip
    assert q.guessable(fair) < 0.6 and q.guessable(told) > 0.95


def test_a_judges_note_must_not_name_the_case_or_say_what_became_of_it():
    good = "holding that a search of a home at night needs a warrant from a judge"
    assert usable(good, "Alpha v. Beta")
    for bad in (
        good + ", overruled on other grounds", good.replace("a judge", "Alpha"),
        "holding for the plaintiff", "the Court said much about searches at night in this case",
    ):  # fmt: skip
        assert not usable(bad, "Alpha v. Beta")
    assert best([(good, 0.2), (good + "  alone.", 0.9)], "Alpha v. Beta") == good + " alone"


def test_a_changed_key_and_an_unsealed_key_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        q.build(tmp_path, tmp_path, tmp_path)
    (tmp_path / "SEAL.json").write_text(json.dumps({"test": {"sha256": "0"}, "dev": {}}))
    (tmp_path / "test.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="not the file that was sealed"):
        q.build(tmp_path, tmp_path, tmp_path)
