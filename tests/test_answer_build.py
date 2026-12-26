"""The commands run on invented cases. No real test answer appears in the repository."""

import json
from datetime import date

import pytest

from counselrag.evals.build import (
    _never_controls,
    _records,
    _was_read,
    _write_packets,
    compare,
    make_review,
    settle,
)
from counselrag.evals.key import Case, Finder
from counselrag.ingest.official_table import Listed, Row

ITEMS = [
    {"item": "0001", "kind": "overruled", "case_id": "a", "name": "Alpha v. Beta",
     "cite": "800 U.S. 1", "year": 1900},
    {"item": "0002", "kind": "control", "case_id": "b", "name": "Gamma v. Delta",
     "cite": "810 U.S. 1", "year": 1910},
    {"item": "0003", "kind": "overruled", "case_id": "c", "name": "Eta v. Theta",
     "cite": "820 U.S. 1", "year": 1920},
]  # fmt: skip


@pytest.fixture
def folder(tmp_path):
    for item in ITEMS:
        item["excerpts"] = [
            {"later_case": "Later v. Case", "later_id": "z", "decided": "1950-01-01",
             "opinion": "majority", "text": f"We now overrule {item['name']}."}
        ]  # fmt: skip
    (tmp_path / "items.jsonl").write_text("\n".join(json.dumps(i) for i in ITEMS))
    return tmp_path


def answer(folder, reader, records):
    (folder / "answers" / reader).mkdir(parents=True, exist_ok=True)
    path = folder / "answers" / reader / "packet_01.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records))


def test_packets_do_not_say_which_items_are_controls(folder):
    assert _write_packets(folder / "packets", ITEMS) == 1
    text = (folder / "packets" / "packet_01.txt").read_text()
    assert text.count("=== ITEM") == 3 and "We now overrule Alpha v. Beta." in text
    assert "control" not in text.lower() and "kind" not in text


def test_only_settled_items_are_confirmed(folder):
    yes = {"answer": "overruled", "passage": "A"}
    answer(folder, "A", [
        {"item": "0001", **yes, "quote": "now overrule Alpha"},
        {"item": "0002", "answer": "not_overruled", "quote": "overrule Gamma"},
        {"item": "0003", **yes, "quote": "words that are not there"},
    ])  # fmt: skip
    answer(folder, "B", [
        {"item": "0001", **yes, "quote": "overrule Alpha v. Beta"},
        {"item": "0002", "answer": "not_overruled", "quote": "overrule Gamma"},
        {"item": "0003", **yes, "quote": "overrule Eta"},
    ])  # fmt: skip
    totals = compare(folder)
    assert totals["results"] == {
        "control: confirmed": 1, "overruled: confirmed": 1, "overruled: look again": 1
    }  # fmt: skip
    assert totals["problems"] == {"A: quote not in the passages": 1}
    [again] = (json.loads(x) for x in (folder / "look_again.jsonl").read_text().splitlines())
    assert again["item"] == "0003" and again["readings"]["B"]["quote"] == "overrule Eta"


def test_totals_never_name_a_case(folder):
    answer(folder, "A", [])
    answer(folder, "B", [])
    printed = json.dumps(compare(folder))
    assert "missing" in printed and not any(i["name"] in printed for i in ITEMS)


def test_listed_decisions_can_never_be_controls_even_after_the_cutoff():
    cases = [
        Case("old", "Alpha v. Beta", date(1984, 1, 1), "800 U.S. 1"),
        Case("overruler", "Gamma v. Delta", date(2024, 1, 1), "801 U.S. 1"),
        Case("chevron", "Chevron U.S.A. Inc. v. NRDC", date(1984, 6, 25), "467 U.S. 837"),
        Case("free", "Eta v. Theta", date(1984, 1, 1), "802 U.S. 1"),
    ]
    listed = [
        Listed("Gamma v. Delta", "801 U.S. 1", 2024),
        Listed("Alpha v. Beta", "800 U.S. 1", 1984),
    ]
    row = Row(listed[0], (listed[1],))
    assert _never_controls([row], Finder(cases)) == {"old", "overruler", "chevron"}


def test_a_second_decision_in_a_listed_dispute_is_not_a_control():
    cases = [
        Case("listed", "Alpha v. Board of Education", date(1950, 1, 1), "800 U.S. 1"),
        Case("again", "Board of Education v. Alpha", date(1951, 1, 1), "801 U.S. 1"),
        Case("much-later", "Alpha v. Board of Education", date(1980, 1, 1), "802 U.S. 1"),
        Case("other", "Gamma v. Board of Education", date(1950, 1, 1), "803 U.S. 1"),
    ]
    row = Row(Listed("Eta v. Theta", "804 U.S. 1", 1960), (Listed("", "800 U.S. 1", 1950),))
    assert _never_controls([row], Finder(cases)) == {"listed", "again"}


def test_a_control_is_read_again_only_if_there_is_new_overruling_language():
    about = {"cite": "800 U.S. 1", "name": "Alpha v. Beta"}
    seen = {"text": "Alpha v. Beta, 800 U.S. 1, was not overruled."}
    plain = {"text": "See Alpha v. Beta, 800 U.S. 1."}
    new = {"text": "Alpha v. Beta, 800 U.S. 1, has been overruled."}
    before = {**about, "excerpts": [seen]}
    assert _was_read({**about, "excerpts": [seen, plain]}, before)
    assert not _was_read({**about, "excerpts": [seen, new]}, before)
    assert not _was_read({**about, "excerpts": [plain]}, None)


def test_doubtful_controls_are_dropped_and_open_items_reach_the_owner(folder):
    yes = {"answer": "overruled", "quote": "We now overrule"}
    no = {"answer": "not_overruled", "quote": "We now overrule"}
    for reader, answers in {"A": (yes, yes, yes), "B": (yes, no, no)}.items():
        records = [{"item": f"000{n}", **x} for n, x in enumerate(answers, 1)]
        answer(folder, reader, records)
    assert settle(folder)["control: third reading"] == 1
    assert _records(folder / "excluded_controls.jsonl") == []
    with pytest.raises(SystemExit):
        make_review(folder)
    (folder / "deeper_items.jsonl").write_text("\n".join(json.dumps(i) for i in ITEMS[1:]))
    answer(folder, "C", [{"item": "0002", **yes}, {"item": "0003", **no}])
    assert settle(folder) == {
        "control: excluded": 1, "overruled: owner": 1, "overruled: settled": 1
    }  # fmt: skip
    assert [r["case_id"] for r in _records(folder / "excluded_controls.jsonl")] == ["b"]
    assert make_review(folder) == {"open": 1, "spot_checks": 1}
    page = (folder / "review.html").read_text()
    assert "Alpha v. Beta" in page and "Eta v. Theta" in page and "Gamma v. Delta" not in page


def test_replacement_controls_are_dropped_on_any_doubt(folder):
    yes = {"answer": "overruled", "quote": "We now overrule"}
    no = {"answer": "not_overruled", "quote": "We now overrule"}
    answer(folder, "A", [{"item": f"000{n}", **yes} for n in (1, 2, 3)])
    answer(folder, "B", [{"item": f"000{n}", **no} for n in (1, 2, 3)])
    totals = settle(folder, drop_doubtful=True)
    assert totals == {"control: excluded": 1, "overruled: third reading": 2}
    [dropped] = _records(folder / "excluded_controls.jsonl")
    assert dropped["readings"] == {"A": "overruled", "B": "not_overruled"}
