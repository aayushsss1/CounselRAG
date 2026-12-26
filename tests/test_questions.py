import json
import random
import re
from collections import Counter
from datetime import date

import pytest

from counselrag.evals import questions as q
from counselrag.evals.descriptions import best, clean, usable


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


RECORDS = [
    ("Miller v. Stone", ["801 U. S. 7", "830 U.S. 900"]),
    ("Carter v. United States Jane Carter v. The United States", []),
    ("Hayes v. Ohio", []),
    ("In re Hayes and the Stone Company", []),
    *(("Old v. New", [f"{800 + n} U.S. 990"]) for n in range(80)),
]
DECISIONS = [
    (name, 1900 + 10 * decade)
    for decade in range(6)
    for name in ("Miller v. Stone", "Carter v. United States", "Hayes v. Ohio")
]


def test_parties_have_met_if_any_record_names_both():
    real = q.RealCases(RECORDS, DECISIONS)
    assert real.met("Stone", "Miller") and real.met("Hayes", "Stone Co.")
    assert real.met("Carter", "United States") and not real.met("Miller", "United States")
    assert real.met("X", "Stone")  # too short to tell


def test_unanswerable_questions_use_no_real_case_or_a_date_after_the_collection():
    real = q.RealCases(RECORDS, DECISIONS)
    found = q.unanswerable(KEY, real, 40, random.Random(3))
    assert {x["answer"]["status"] for x in found} == {q.UNKNOWN}
    assert Counter(x["missing"] for x in found) == {"date": 20, "case": 20}
    for x in found:
        assert (x["as_of"] > str(q.AS_OF)) == ("Good" in x["question"])
        if x["missing"] == "case":
            assert x["cite"] not in real.cites
            assert not any(name in x["question"] for name, _ in DECISIONS)
    assert any("United States, " in x["question"] for x in found)  # not only "Word v. Word"


def test_no_wording_belongs_to_one_answer_unless_the_date_itself_decides():
    real = q.RealCases(RECORDS, DECISIONS)
    found = [
        *q.main_questions(KEY, {}),
        *q.dated_questions(KEY, DECIDED, 40, random.Random(1)),
        *q.premise_questions(KEY, 40, random.Random(2)),
        *q.unanswerable(KEY, real, 40, random.Random(3)),
    ]
    forms = {}
    for x in found:
        form = re.sub(r"[A-Z]\w* v\. [\w ]+, \d+ U\.S\. \d+ \(\d+\)", "CASE", x["question"])
        assert form.count("CASE") in (1, 2)
        if x["as_of"] <= str(q.AS_OF):
            form = re.sub(r"January 1, \d+", "DATE", form)
            forms.setdefault(form, Counter())[x["answer"]["status"]] += 1
    assert len(forms) == 4
    assert all(max(counts.values()) <= 0.5 * counts.total() for counts in forms.values())


def test_cases_with_an_unsure_overruler_are_scored_on_status_only():
    key = [{**KEY[0], "overruler_unsure": True}, *KEY[1:]]
    assert [x["overruler_unsure"] for x in q.main_questions(key, {})[:2]] == [True, False]
    for seed in range(5):
        found = q.premise_questions(key, 40, random.Random(seed))
        assert KEY[0]["cite"] not in {x["cite"] for x in found}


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

    def label(x):
        return "status" in x["answer"] and x["answer"]["status"] != q.NO

    assert q.guessable(fair, label) < 0.6 and q.guessable(told, label) > 0.95


def test_always_giving_the_common_answer_counts_as_guessing():
    rare = [{"question": f"Was case {n} overruled?", "group": f"g{n}", "rare": n % 10 == 0}
            for n in range(200)]  # fmt: skip
    assert q.guessable(rare, lambda x: x["rare"]) < 0.6


def test_a_judges_note_must_not_name_the_case_or_say_what_became_of_it():
    good = "holding that a search of a home at night needs a warrant from a judge"
    assert usable(good, "Alpha v. Beta")
    for bad in (
        good + ", overruled on other grounds", good.replace("a judge", "Alpha"),
        "holding for the plaintiff", "the Court said much about searches at night in this case",
    ):  # fmt: skip
        assert not usable(bad, "Alpha v. Beta")
    assert not usable("affirming a judgment that a search of a home at night was lawful", "A v. B")
    assert not usable("holding the same for searches of a home at night by the police", "A v. B")
    assert best([(good, 0.2), (good + "  alone.", 0.9)], "Alpha v. Beta") == good + " alone"


def test_a_changed_key_and_an_unsealed_key_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        q.build(tmp_path, tmp_path, tmp_path)
    (tmp_path / "SEAL.json").write_text(json.dumps({"test": {"sha256": "0"}, "dev": {}}))
    (tmp_path / "test.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="not the file that was sealed"):
        q.build(tmp_path, tmp_path, tmp_path)


def test_a_judges_note_loses_marks_that_only_some_notes_have():
    note = "holding that “ ‘caused’ [the] check” is the States’ and *394 a judge’s “[r]ule”"
    assert clean(note) == "holding that caused the check is the States' and a judge's rule"
