import json
import re

import pytest

from counselrag.evals.review import page, pick, read_answers, shorten


def item(number, text="The Court overruled <it>."):
    shown = {"later_case": "Later & Co. v. Case", "decided": "1950-01-01", "opinion": "dissent",
             "later_id": "new"}  # fmt: skip
    return {
        "item": number, "name": "Alpha v. Beta", "cite": "800 U.S. 1", "year": 1900,
        "kind": "control", "excerpts": [{**shown, "text": text}],
        "readings": {"A": {"answer": "overruled"}},
    }  # fmt: skip


def test_the_page_escapes_text_and_marks_who_is_speaking():
    text = page([item("0001")], "v1")
    assert "<mark>overruled</mark> &lt;it&gt;" in text and "Later &amp; Co." in text
    assert "a dissent" in text
    assert "Alpha &amp; Co. fails" in page([item("0001", "Alpha &amp; Co. fails")], "v1")


def test_the_page_does_not_reveal_what_is_expected_or_what_readers_said():
    text = page([item("0001")], "v1")
    assert "control" not in text and "readings" not in text


def test_the_page_loads_nothing_from_outside():
    text = page([item("0001")], "v1")
    assert "http" not in text and "src=" not in text


def test_every_doubtful_item_and_a_sample_of_settled_ones_are_included():
    doubtful = [item(f"d{i}") for i in range(3)]
    settled = [item(f"s{i}") for i in range(100)]
    chosen = [i["item"] for i in pick(doubtful, settled, 10, seed=1)]
    assert len(chosen) == 13 and {"d0", "d1", "d2"} <= set(chosen)
    assert chosen == [i["item"] for i in pick(doubtful, settled, 10, seed=1)]


def test_unanswered_items_are_ignored_and_unknown_answers_refused():
    answers = {"0001": {"answer": "overruled", "note": ""}, "0002": {"answer": "", "note": "?"}}
    assert list(read_answers(json.dumps(answers))) == ["0001"]
    with pytest.raises(ValueError):
        read_answers('{"0001": {"answer": "maybe"}}')


def passage(year, text, opinion="majority", later_id="new"):
    return {"later_case": f"Later{year} v. Case", "later_id": later_id, "text": text,
            "decided": f"{year}-01-01", "opinion": opinion}  # fmt: skip


def views(chosen):
    """The years of the passages in view, and of those below."""
    parts = page([chosen], "v1").split("<main>")[1].split("<details>")
    return tuple(re.findall(r"Later(\d+) v", part) for part in parts)


def test_two_passages_are_chosen_by_a_fixed_rule_and_shown_by_date():
    chosen = item("0001")
    plain, strong = "See Alpha v. Beta, 800 U.S. 1.", "Alpha v. Beta, 800 U.S. 1, is overruled."
    chosen["excerpts"] = [
        passage(1960, plain), passage(1970, strong, "dissent"), passage(1950, strong),
        passage(1980, plain),
    ]  # fmt: skip
    assert views(chosen) == (["1950", "1970"], ["1950", "1960", "1970", "1980"])


def test_what_a_reader_relied_on_can_be_found_below_and_is_not_marked():
    chosen = item("0001")
    chosen["excerpts"] = [
        passage(1950 + n, f"Alpha v. Beta, 800 U.S. 1, is overruled. {n}") for n in range(9)
    ]
    chosen["excerpts"].append(passage(1990, "They relied on this.", "dissent"))
    before = views(chosen)
    assert "1990" not in before[0] + before[1]
    chosen["evidence"] = [9]
    after = views(chosen)
    assert after[0] == before[0] and "1990" in after[1] and len(after[1]) == 4
    assert "evidence" not in page([chosen], "v1")


def test_a_passage_that_names_the_case_goes_before_one_that_does_not():
    chosen = item("0001")
    chosen["excerpts"] = [
        passage(1950, "See Alpha v. Beta."), passage(1960, "Nothing about it."),
        passage(1970, "Nothing again."), passage(1940, "Alpha was sound.", "dissent"),
    ]  # fmt: skip
    assert views(chosen)[0] == ["1940", "1950"]


def test_the_decision_that_is_said_to_overrule_is_always_in_view():
    chosen = item("0001")
    strong = "Alpha v. Beta, 800 U.S. 1, is overruled."
    chosen["excerpts"] = [passage(1960 + n, strong, later_id="other") for n in range(3)]
    chosen["excerpts"].append(passage(1950, "Alpha v. Beta fails.", later_id="claimed"))
    chosen["claimed_by"] = "claimed"
    assert views(chosen)[0] == ["1950", "1962"]


def test_every_item_has_the_same_layout():
    one, many = item("0001"), item("0002")
    many["excerpts"] = [passage(1950 + n, "Alpha v. Beta is overruled.") for n in range(10)]
    text = page([one, many], "v1")
    assert text.count("<summary>Longer passages</summary>") == 2
    assert len(views(many)[1]) == 4


def test_long_passages_are_cut_to_the_part_about_the_case():
    cite, filler = "800 U.S. 1", "filler words here " * 200
    text = f"start {filler} overruled a motion {filler} Alpha v. Beta is overruled {filler} end"
    cut = shorten(text, cite, "Alpha v. Beta")
    assert "Alpha v. Beta is overruled" in cut and len(cut) < 720
    assert "motion" not in cut and cut.startswith("… ") and cut.endswith(" …")
    assert shorten("Short.", cite, "Alpha v. Beta") == "Short."
    assert len(shorten(filler, cite, "Alpha v. Beta")) < 720
