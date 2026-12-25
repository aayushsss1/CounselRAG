"""The commands run on invented cases. No real test answer appears in the repository."""

import json

import pytest

from counselrag.evals.build import _write_packets, compare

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
        {"item": "0002", "answer": "cannot_tell"},
        {"item": "0003", **yes, "quote": "words that are not there"},
    ])  # fmt: skip
    answer(folder, "B", [
        {"item": "0001", **yes, "quote": "overrule Alpha v. Beta"},
        {"item": "0002", "answer": "cannot_tell"},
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
