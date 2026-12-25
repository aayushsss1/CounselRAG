import random
from datetime import date

import pytest

from counselrag.evals import questions as q


def overruled(n, part="test", in_part=False, year=1950):
    return {"cite": f"{800 + n} U.S. 1", "name": f"Old{n} v. Case", "year": 1900 + n,
            "label": "overruled", "by": [f"{900 + n} U.S. 1"], "by_names": [f"New{n} v. Case"],
            "by_years": [year + n], "in_part": in_part, "group": f"g{n}", "part": part,
            "paired": True}  # fmt: skip


def control(n, part="test"):
    return {"cite": f"{850 + n} U.S. 1", "name": f"Good{n} v. Case", "year": 1900 + n,
            "label": "control", "group": f"g{n}", "part": part}  # fmt: skip


KEY = [overruled(n) for n in range(6)] + [control(n) for n in range(6)]
DECIDED = {f"{900 + n} U.S. 1": date(1950 + n, 6, 1) for n in range(6)}


def test_overruled_cases_and_controls_are_asked_in_the_same_words():
    old, good = q.main_questions([overruled(1, in_part=True), control(1)])
    assert old["question"].replace("Old1", "X").replace("801", "0") == good["question"].replace(
        "Good1", "X"
    ).replace("851", "0")
    assert old["answer"] == {
        "status": "overruled_in_part", "by": ["901 U.S. 1"], "years": [1951]
    }  # fmt: skip
    assert good["answer"] == {"status": "no_overruling_found"}


def test_the_answer_depends_on_the_date():
    found = q.dated_questions(KEY, DECIDED, random.Random(1))
    assert len(found) == 6
    for x in found:
        overruled_in = DECIDED[x["cite"].replace("80", "90", 1)]
        late = date.fromisoformat(x["as_of"]) > overruled_in
        assert x["answer"]["status"] == ("overruled" if late else "no_overruling_found")
    assert {x["answer"]["status"] for x in found} == {"overruled", "no_overruling_found"}


def test_a_false_premise_is_really_false():
    for x in q.false_premises(KEY, random.Random(2)):
        wrong = x["answer"].get("wrongly_credited")
        if wrong:
            assert wrong in x["question"] and wrong not in x["answer"]["by"]
        else:
            assert "Good" in x["question"] and x["answer"]["status"] == "no_overruling_found"


def test_unanswerable_questions_use_no_real_case_or_a_date_after_the_collection():
    found = q.unanswerable(KEY, {c["cite"] for c in KEY}, random.Random(3))
    assert {x["answer"]["status"] for x in found} == {"cannot_determine"}
    for x in found:
        late = x["as_of"] > str(q.AS_OF)
        assert late == ("Good" in x["question"])
        assert late or x["cite"] not in {c["cite"] for c in KEY}


def test_an_invented_case_that_turns_out_to_exist_is_drawn_again():
    [first] = q.unanswerable([control(1)], set(), random.Random(4))
    [second] = q.unanswerable([control(1)], {first["cite"]}, random.Random(4))
    assert second["cite"] != first["cite"]


def test_outcomes_are_balanced_so_that_guessing_one_answer_does_not_help():
    cases = [{**control(n), "case_id": str(n)} for n in range(40)]
    codes = {str(n): "2" if n < 30 else "3" if n < 34 else "8" if n < 38 else "" for n in range(40)}
    found = q.outcome_questions(cases, codes, random.Random(5))
    counts = {a: sum(x["answer"]["status"] == a for x in found) for a in ("affirmed", "reversed")}
    assert counts == {"affirmed": 4, "reversed": 4} and len(found) == 12


def test_questions_need_a_sealed_key(tmp_path):
    with pytest.raises(SystemExit):
        q.build(tmp_path, tmp_path, tmp_path)
