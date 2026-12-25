import json

import pytest

from counselrag.evals.review import page, pick, read_answers


def item(number, text="The Court overruled <it>."):
    shown = {"later_case": "Later & Co. v. Case", "decided": "1950-01-01", "opinion": "dissent"}
    return {
        "item": number, "name": "Alpha v. Beta", "cite": "800 U.S. 1", "year": 1900,
        "kind": "control", "excerpts": [{**shown, "text": text}],
        "readings": {"A": {"answer": "overruled"}},
    }  # fmt: skip


def test_the_page_escapes_text_and_marks_who_is_speaking():
    text = page([item("0001")], "v1")
    assert "<mark>overruled</mark> &lt;it&gt;" in text and "Later &amp; Co." in text
    assert "a dissent" in text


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


def test_the_passage_a_reader_relied_on_comes_first_with_its_quote_marked():
    chosen = item("0001")
    second = {**chosen["excerpts"][0], "text": "We now\nhold that <it> fails."}
    chosen["excerpts"] = [chosen["excerpts"][0], second]
    chosen["relied_on"] = {"passage": "B", "quote": "now hold that <it>"}
    text = page([chosen], "v1")
    assert "We <mark>now\nhold that &lt;it&gt;</mark> fails." in text
    assert (
        text.index("<mark>now") < text.index("More passages (1)") < text.index("overruled</mark>")
    )


def test_long_passages_are_shortened_around_the_quotation_and_kept_in_full_below():
    chosen = item(
        "0001", "start " + "filler " * 600 + "the deciding words " + "filler " * 600 + "end"
    )
    chosen["relied_on"] = {"passage": "A", "quote": "the deciding words"}
    text = page([chosen], "v1")
    shown, folded = text.split("<details>")
    assert "<mark>the deciding words</mark>" in shown
    assert "start filler" not in shown and "start filler" in folded
