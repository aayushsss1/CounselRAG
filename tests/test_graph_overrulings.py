from datetime import date

import pyarrow.parquet as pq
import pytest

from counselrag.graph.mentions import Cited, mentions, with_tokens
from counselrag.graph.overrule import picked
from counselrag.graph.overrulings import (
    Opinion,
    answer,
    calls,
    find,
    read,
    read_held_out,
    settle,
    short_name,
)
from counselrag.graph.store import OVERRULINGS

CASES = {
    "alpha": ("ALPHA, SHERIFF v. ADAMS et al.", date(1950, 1, 2)),
    "beta": ("BETA CO. v. BAKER", date(1960, 1, 2)),
    "gamma": ("GAMMA v. GREEN", date(1970, 1, 2)),
    "late": ("LATE v. LARGE", date(1990, 1, 2)),
}


def opinion(text: str, case_id: str = "gamma", type: str = "majority", **cites: str) -> Opinion:
    cited = [
        Cited(text.index(words), text.index(words) + len(words), cited, "")
        for cited, words in cites.items()
    ]
    return Opinion("op-1", case_id, type, text, cited)


def test_a_clear_sentence_needs_no_model():
    text = "701 U. S. 1, overruled in part by 702 U. S. 2; see others. We overrule 703 U. S. 3."
    x = opinion(text, "late", alpha="701 U. S. 1", beta="702 U. S. 2", gamma="703 U. S. 3")
    links, unclear = read(x, CASES)
    assert [(x.overruled, x.overruling, x.part) for x in links] == [
        ("alpha", "beta", True),
        ("gamma", "late", False),
    ]
    assert text[links[1].start : links[1].end] == "We overrule 703 U. S. 3."
    assert unclear == []
    assert [x["scope"] for x in settle(links, [], {})] == ["part", "unclear"]


def test_a_sentence_that_points_back_is_a_question():
    text = (
        "We begin with 701 U. S. 1 and 702 U. S. 2. Both cases are wrong. They are now overruled."
        " We affirm."
    )
    links, (x,) = read(opinion(text, alpha="701 U. S. 1", beta="702 U. S. 2"), CASES)
    assert links == []
    assert (x.overruling, x.choices) == ("gamma", ("alpha", "beta"))
    assert text[x.start : x.end] == x.sentence == "They are now overruled."
    assert x.speaker == "the opinion of the Court in Gamma v. Green (1970)"
    assert x.passage == (
        "We begin with [A] Alpha v. Adams (1950) and [B] Beta Co. v. Baker (1960). Both cases are"
        " wrong. **They are now overruled.** We affirm."
    )


def test_a_long_passage_is_cut_between_words():
    text = "word " * 600 + "See 701 U. S. 1. It is overruled. More " + "more " * 200 + "end."
    _, (x,) = read(opinion(text, alpha="701 U. S. 1"), CASES)
    assert x.passage.startswith("word word") and x.passage.endswith("more more")
    assert 1500 < len(x.passage) < 1700


def test_nothing_is_overruled_by_an_earlier_decision():
    text = "704 U. S. 4, overruled by 702 U. S. 2."
    assert read(opinion(text, late="704 U. S. 4", beta="702 U. S. 2"), CASES) == ([], [])
    text = "It was 704 U. S. 4. We overrule it."
    assert read(opinion(text, late="704 U. S. 4"), CASES) == ([], [])


def test_a_sentence_must_say_which_decision_did_it():
    text = "701 U. S. 1 has long been overruled."
    assert read(opinion(text, alpha="701 U. S. 1"), CASES) == ([], [])


def test_the_model_must_be_sure():
    text = "See 701 U. S. 1; 702 U. S. 2. Both are overruled."
    _, (x,) = read(opinion(text, alpha="701 U. S. 1", beta="702 U. S. 2"), CASES)

    def found(**picks: float) -> list[tuple[str, float]]:
        return [(y["overruled"], y["confidence"]) for y in settle([], [x], {x.key: picks})]

    assert found(A=0.9, B=0.8) == [("alpha", 0.9), ("beta", 0.8)]
    assert found(A=0.9, B=0.4) == [("alpha", 0.9)]
    assert found(C=0.9) == found() == []  # a letter that was not offered, and "None"


@pytest.mark.parametrize(
    ("words", "letters"),
    [
        ("B", "B"),
        ("A|,| C", "AC"),
        ("[A]", "A"),
        ("None", ""),
        ("A|,| A", "A"),
        ("A| and| B", "AB"),
        ("A| decision", ""),
    ],
)
def test_the_letters_in_an_answer(words, letters):
    assert "".join(picked([(word, -0.1) for word in words.split("|")])) == letters


def test_answers_are_kept_and_a_run_can_go_on_later(tmp_path):
    text = "See 701 U. S. 1. It is overruled. See 702 U. S. 2. It is overruled."
    _, unclear = read(opinion(text, alpha="701 U. S. 1", beta="702 U. S. 2"), CASES)
    file, asked = tmp_path / "answers.jsonl", []

    def ask(passage: str, speaker: str, sentence: str, model: str) -> dict[str, float]:
        asked.append(sentence)
        return {"A": 0.9}

    assert answer(unclear, file, "small", ask, seconds=-1) == {}
    assert len(answer(unclear, file, "small", ask)) == len(asked) == 2
    assert len(answer(unclear, file, "small", ask)) == len(asked) == 2  # nothing asked again
    answer(unclear, file, "other", ask)
    assert len(asked) == 4  # the answers of one model are not those of another


@pytest.mark.parametrize(
    ("name", "short"),
    [
        ("DEMPSEY, KEEPER OF THE PENITENTIARY v. MOORE", "Dempsey v. Moore (1923)"),
        ("ALPHA et al. v. ADAMS et ux.", "Alpha v. Adams (1923)"),
        ("ex parte WISNER", "Ex Parte Wisner (1923)"),
    ],
)
def test_short_names(name, short):
    assert short_name(name, 1923) == short


def test_rows_fit_the_table(tmp_path):
    import pyarrow as pa

    links, _ = read(opinion("We overrule 701 U. S. 1 today.", alpha="701 U. S. 1"), CASES)
    rows = [row | {"evidence": "…"} for row in settle(links, [], {})]
    pq.write_table(pa.Table.from_pylist(rows, OVERRULINGS), tmp_path / "x.parquet")
    assert pq.read_table(tmp_path / "x.parquet").num_rows == 1


def test_nothing_about_a_test_decision_is_kept():
    text = "701 U. S. 1, overruled by 702 U. S. 2. We overrule 703 U. S. 3."
    x = opinion(text, "late", alpha="701 U. S. 1", beta="702 U. S. 2", gamma="703 U. S. 3")

    def overruled(held_out: set[str]) -> list[str]:
        return [y.overruled for y in find([x], CASES, 1, held_out)[0]]

    assert overruled(set()) == ["alpha", "gamma"]
    assert overruled({"alpha"}) == overruled({"beta"}) == ["gamma"]
    assert overruled({"late"}) == []


def test_the_model_may_pick_a_test_decision_but_it_is_dropped():
    text = "See 701 U. S. 1; 702 U. S. 2. Both are overruled."
    x = opinion(text, alpha="701 U. S. 1", beta="702 U. S. 2")
    _, (asked,) = find([x], CASES, 1, {"alpha"})
    assert "[A] Alpha" in asked.passage and asked.choices == ("", "beta")
    rows = settle([], [asked], {asked.key: {"A": 1.0, "B": 1.0}})
    assert [row["overruled"] for row in rows] == ["beta"]
    assert find([x], CASES, 1, {"alpha", "beta"}) == find([x], CASES, 1, {"gamma"}) == ([], [])


def test_masked_passages_name_no_party():
    text = "We begin with 701 U. S. 1 and 702 U. S. 2. Both are overruled."
    x = opinion(text, alpha="701 U. S. 1", beta="702 U. S. 2")
    _, (asked,) = read(x, CASES, masked=True)
    assert (
        asked.passage == "We begin with [A] Decision 1 and [B] Decision 2. **Both are overruled.**"
    )
    assert asked.speaker == "the opinion of the Court in Decision 0"


def test_the_list_of_test_decisions_must_make_sense(tmp_path):
    file = tmp_path / "held_out.txt"
    file.write_text("1900-001 \ncite:700 U.S. 1\n\n", "utf-8")
    assert read_held_out(file, ["1900-001", "1950-009"]) == {"1900-001", "cite:700 U.S. 1"}
    for nonsense in ("", "\n", "something else\n"):
        file.write_text(nonsense, "utf-8")
        with pytest.raises(ValueError):
            read_held_out(file, ["1900-001"])


def test_a_program_cannot_forget_the_test_decisions():
    with pytest.raises(TypeError):
        find([], CASES, 1)


def test_every_decision_in_the_words_is_noted():
    """So that evidence that also tells about a test decision can be hidden."""
    text = "701 U. S. 1 and 702 U. S. 2 were overruled in 703 U. S. 3."
    x = opinion(text, "late", alpha="701 U. S. 1", beta="702 U. S. 2", gamma="703 U. S. 3")
    (link,), _ = find([x], CASES, 1, {"alpha"})
    assert (link.overruled, link.names) == ("beta", {"alpha", "beta", "gamma"})


def test_a_short_name_of_a_test_decision_is_noticed():
    x = opinion("See 702 U. S. 2.", "late", beta="702 U. S. 2")
    assert calls("The Beta rule falls with it.", x, CASES, {"beta"})
    assert not calls("The Gamma rule falls with it.", x, CASES, {"beta"})
    assert not calls("The Beta rule falls with it.", x, CASES, {"alpha"})


def test_an_opinion_cannot_report_a_later_overruling():
    text = "701 U. S. 1, overruled by 704 U. S. 4."
    assert read(opinion(text, alpha="701 U. S. 1", late="704 U. S. 4"), CASES) == ([], [])


def test_an_overruling_in_part_stays_one():
    text = "We overrule 701 U. S. 1. So 701 U. S. 1 is overruled to the extent that it differs."
    second = text.rindex("701")
    first = text.index("701")
    cited = [Cited(first, first + 11, "alpha", ""), Cited(second, second + 11, "alpha", "")]
    links, _ = read(Opinion("op-1", "gamma", "majority", text, cited), CASES)
    assert len(links) == 2
    for order in (links, links[::-1]):
        assert [x["scope"] for x in settle(order, [], {})] == ["part"]


def test_rows_name_the_model_that_was_asked():
    _, (x,) = read(opinion("See 701 U. S. 1. It is overruled.", alpha="701 U. S. 1"), CASES)
    (found,) = settle([], [x], {x.key: {"A": 0.9}}, "other:7b")
    assert found["extractor"].startswith("other:7b+")


def test_a_cut_off_answer_is_asked_again(tmp_path):
    _, unclear = read(opinion("See 701 U. S. 1. It is overruled.", alpha="701 U. S. 1"), CASES)
    file = tmp_path / "answers.jsonl"
    file.write_text('{"key": "k", "model": "small", "answer": {}}\n{"key": "x", "mod', "utf-8")
    known = answer(unclear, file, "small", lambda *_: {"A": 0.9})
    assert known.keys() == {"k", unclear[0].key}
    assert len(file.read_text("utf-8").splitlines()) == 2


@pytest.mark.parametrize(
    ("text", "cite", "name", "tokens"),
    [
        ("We overrule Beta Co. v. Baker, 702 U. S. 2 (1960).", "702 U. S. 2", "Co. v. Baker",
         "We overrule §0§."),
        ("Unlike City of Beta v. Baker, 702 U. S. 2, it stands.", "702 U. S. 2", "Beta v. Baker",
         "Unlike §0§, it stands."),
        ("Beta v. Baker (9 Wall. 353) is overruled.", "9 Wall. 353", "Beta v. Baker",
         "§0§ is overruled."),
        ("It sued the Government. See Beta Co. v. Baker, 702 U. S. 2.", "702 U. S. 2",
         "Co. v. Baker", "It sued the Government. See §0§."),
        ("So said the Court. Beta Co. v. Baker, 702 U. S. 2.", "702 U. S. 2", "Co. v. Baker",
         "So said the Court. §0§."),
    ],
)  # fmt: skip
def test_the_whole_name_goes_into_the_token(text, cite, name, tokens):
    start = text.index(cite)
    found = mentions(text, [Cited(start, start + 11, "beta", name)], {"beta": "BETA CO. v. BAKER"})
    assert with_tokens(text, found).text == tokens


def test_citations_in_a_row_stay_apart():
    text = "We overrule 701 U. S. 1, 702 U. S. 2, and 703 U. S. 3."
    x = opinion(text, "late", alpha="701 U. S. 1", beta="702 U. S. 2", gamma="703 U. S. 3")
    assert [y.overruled for y in read(x, CASES)[0]] == ["alpha", "beta", "gamma"]


def test_a_short_name_inside_a_longer_one_is_another_case():
    text = "Beta v. Baker, 702 U. S. 2, was plain. " + "It was long ago. " * 20
    text += "Beta & Western Ry. Co. v. Bolle is new. Beta is old."
    found = mentions(text, [Cited(15, 26, "beta", "Beta v. Baker")], {"beta": "BETA v. BAKER"})
    assert with_tokens(text, found).text.endswith(
        "Beta & Western Ry. Co. v. Bolle is new. §1§ is old."
    )
