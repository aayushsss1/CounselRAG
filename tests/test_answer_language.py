import bz2
from datetime import date

import pyarrow.parquet as pq
import pytest

from counselrag.evals.answers import Answer, agreement, problem, settle, verdict, well_supported
from counselrag.evals.citations import CitedBefore, keep_known
from counselrag.evals.controls import Features, choose
from counselrag.evals.language import find
from counselrag.evals.reading import (
    MAX_CHARS,
    Opinion,
    excerpts,
    named_otherwise,
    short_names,
    strength,
    widen,
)


def cites(text):
    return [p.cite for p in find(text)]


def test_overruling_language_near_a_citation_is_found():
    assert cites("We decline to overrule Alpha v. Beta, 800 U. S. 1 (1900).") == ["800 U.S. 1"]
    assert cites("Alpha v. Beta, 800 U.S. (3 Wall.) 7, is no longer good law.") == ["800 U.S. 7"]
    assert cites("Alpha v. Beta, 800 U. S. 1. " + "x " * 400 + "It is overruled.") == []


@pytest.mark.parametrize(
    "ruling",
    [
        "The court overruled the motion.",
        "The demurrer was overruled.",
        "He overruled an objection.",
    ],
)
def test_rulings_on_motions_are_not_about_precedent(ruling):
    assert cites(f"See Alpha v. Beta, 800 U. S. 1. {ruling}") == []


def test_the_party_that_later_opinions_use_as_a_short_name():
    assert short_names("United States v. Halper") == ["Halper"]
    assert short_names("Louisville Railroad Co. v. Letson") == ["Louisville", "Letson"]
    assert short_names("Pennsylvania v. New York") == []


def test_a_citation_under_another_name_is_noticed():
    text = "See Gamma v. Delta, 800 U. S. 1."
    assert named_otherwise(text, "800 U.S. 1", "Alpha v. Beta")
    assert not named_otherwise(text, "800 U.S. 1", "Gamma v. Delta")
    assert not named_otherwise(text, "801 U.S. 1", "Alpha v. Beta")


def test_the_courts_own_words_are_always_shown():
    dissents = [
        Opinion("later", "dissent", f"{n} The Court overrules Alpha v. Beta, 800 U. S. 1. " * 3)
        for n in range(5)
    ]
    court = Opinion("later", "majority", "We cannot follow Alpha v. Beta, 800 U. S. 1, any longer.")
    found = excerpts([*dissents, court], "800 U.S. 1", "Alpha v. Beta", limit=3, mentions=True)
    assert len(found) == 3 and "majority" in [x.opinion for x in found]


def test_plain_mentions_are_shown_only_when_asked_for():
    opinion = Opinion("later", "majority", "See Alpha v. Beta, 800 U. S. 1.")
    assert excerpts([opinion], "800 U.S. 1", "Alpha v. Beta", 3, mentions=False) == []
    [shown] = excerpts([opinion], "800 U.S. 1", "Alpha v. Beta", 3, mentions=True)
    assert "Alpha v. Beta" in shown.text


def test_excerpts_stay_short_and_are_copied_exactly():
    text = "word " * 2000 + "We overrule Alpha v. Beta, 800 U. S. 1. " + "word " * 2000
    [shown] = excerpts([Opinion("x", "majority", text)], "800 U.S. 1", "Alpha v. Beta", 3, True)
    assert shown.text in text and len(shown.text) <= MAX_CHARS + 50


def test_wider_passages_keep_whole_paragraphs():
    text = "first paragraph\nsecond one\nthe passage\nfourth one\nlast paragraph"
    assert widen(text, "the passage", 18) == "second one\nthe passage\nfourth one"
    assert widen(text, "the passage", 500) == text


def test_only_citations_between_known_opinions_are_kept(tmp_path):
    source, destination = tmp_path / "map.csv.bz2", tmp_path / "links.parquet"
    rows = "id,depth,cited_opinion_id,citing_opinion_id\n1,1,10,20\n2,1,10,99\n3,1,98,20\n"
    source.write_bytes(bz2.compress(rows.encode()))
    assert keep_known(source, destination, {10, 20}) == 1
    assert pq.read_table(destination).to_pylist() == [{"citing": 20, "cited": 10}]


def test_citations_are_counted_once_per_decision_and_only_before_the_date():
    links = [
        ("b", date(1950, 1, 1), "a"),
        ("b", date(1950, 1, 1), "a"),
        ("c", date(1960, 1, 1), "a"),
    ]
    cited = CitedBefore([*links, ("a", date(1900, 1, 1), "a")])
    assert cited.count("a", date(1960, 1, 1)) == 1
    assert cited.count("a", date(1960, 1, 2)) == 2
    assert cited.count("unknown", date(2000, 1, 1)) == 0


END = date(2020, 1, 1)


def decision(case_id, year=1906, area="1", votes=2, opinions=2, length=9000, hard=True):
    return Features(case_id, date(year, 1, 1), area, votes, opinions, length, hard)


def test_controls_look_like_the_overruled_case_in_every_way_we_measure():
    when = date(1950, 1, 1)
    pool = [
        decision("good", 1907),
        decision("other-issue", area="2"),
        decision("other-decade", 1927),
        decision("famous"),
        decision("famous-later"),
        decision("unanimous", votes=0),
        decision("one-opinion", opinions=1),
        decision("long", length=90000),
        decision("too-late", 1951),
    ]
    links = [(f"c{i}", date(1920, 1, 1), "famous") for i in range(50)]
    links += [(f"d{i}", date(1980, 1, 1), "famous-later") for i in range(50)]
    [pair] = choose({"old": (decision("old"), when)}, pool, CitedBefore(links), END, seed=1)
    assert pair.control == "good" and pair.hard and pair.distance < 1


def test_controls_are_used_once_and_kept_pairs_stay():
    when = date(1950, 1, 1)
    overruled = {f"old{i}": (decision(f"old{i}"), when) for i in "ab"}
    pool = [decision(f"new{i}") for i in range(3)]
    pairs = choose(overruled, pool, CitedBefore([]), END, seed=1)
    assert len({p.control for p in pairs}) == 2
    left = [c for c in pool if c.case_id != pairs[1].control]
    again = choose(overruled, left, CitedBefore([]), END, seed=1, keep=[pairs[0]])
    assert again[0] == pairs[0] and again[1].control not in {pairs[0].control, pairs[1].control}


def test_a_control_nobody_can_check_is_never_chosen():
    overruled = {"old": (decision("old"), date(1950, 1, 1))}
    pool = [decision("near"), decision("next", 1909)]
    asked = []

    def allowed(case_id, control):
        asked.append((case_id, control))
        return control != "near"

    [pair] = choose(overruled, pool, CitedBefore([]), END, seed=1, allowed=allowed)
    assert pair.control == "next" and asked == [("old", "near"), ("old", "next")]
    assert choose(overruled, pool, CitedBefore([]), END, seed=1, allowed=lambda *_: False) == []


ITEM = {"excerpts": [{"text": "That decision is hereby\noverruled, and “so be it.”"}]}


def test_quotes_must_be_in_the_passage():
    assert problem(Answer("1", "overruled", "A", "decision is hereby overruled"), ITEM) == ""
    assert problem(Answer("1", "overruled", "A", 'and "so be it."'), ITEM) == ""
    assert (
        problem(Answer("1", "overruled", "A", "we overrule it"), ITEM)
        == "quote not in the passages"
    )
    assert problem(Answer("1", "overruled"), ITEM) == "no quote"
    assert problem(Answer("1", "cannot_tell"), ITEM) == ""
    assert problem(Answer("1", "yes", "A", "overruled"), ITEM) == "unknown answer"
    assert problem(None, ITEM) == "missing"


def test_one_doubtful_reading_is_enough_to_look_again():
    yes, part, no = (Answer("1", x) for x in ("overruled", "overruled_in_part", "not_overruled"))
    unsure = Answer("1", "cannot_tell")
    assert verdict("overruled", yes, part) == "confirmed"
    assert verdict("overruled", yes, unsure) == verdict("overruled", no, no) == "look again"
    assert verdict("control", no, no) == "confirmed"
    assert verdict("control", no, unsure) == verdict("control", no, part) == "look again"


def test_agreement_corrects_for_chance():
    yes, no = Answer("1", "overruled"), Answer("1", "not_overruled")
    assert agreement([(yes, yes), (no, no)]) == {"items": 2, "agree": 1.0, "kappa": 1.0}
    assert agreement([(yes, no), (no, yes)])["kappa"] == -1.0


@pytest.mark.parametrize(
    ("kind", "a", "b", "c", "expected"),
    [
        ("overruled", "overruled", "overruled_in_part", None, "settled"),
        ("overruled", "overruled", "not_overruled", None, "third reading"),
        ("overruled", "overruled", "not_overruled", "overruled", "settled"),
        ("overruled", "cannot_tell", "not_overruled", "overruled", "owner"),
        ("overruled", "overruled", "not_overruled", "cannot_tell", "owner"),
        ("control", "not_overruled", "cannot_tell", None, "third reading"),
        ("control", "not_overruled", "cannot_tell", "not_overruled", "settled"),
        ("control", "overruled", "not_overruled", "not_overruled", "excluded"),
        ("control", "overruled", "not_overruled", "cannot_tell", "excluded"),
        ("control", "overruled", "overruled", "not_overruled", "excluded"),
    ],
)
def test_three_readings_become_a_label(kind, a, b, c, expected):
    assert settle(kind, Answer("1", a), Answer("1", b), c and Answer("1", c)) == expected


def test_a_wrong_quotation_always_needs_a_third_reading():
    yes = Answer("1", "overruled")
    assert settle("overruled", yes, yes, None, clear=False) == "third reading"


@pytest.mark.parametrize(
    ("answers", "opinion", "later_id", "expected"),
    [
        (("rejected_without_saying_so",) * 2, "majority", "new", True),
        (("rejected_without_saying_so",) * 2, "dissent", "new", False),
        (("rejected_without_saying_so",) * 2, "dissent", "newer", False),
        (("overruled", "cannot_tell"), "dissent", "new", False),
        (("overruled", "overruled_in_part"), "dissent", "new", True),
        (("overruled", "cannot_tell"), "dissent", "newer", True),
    ],
)
def test_hints_in_a_separate_opinion_are_not_enough(answers, opinion, later_id, expected):
    passage = {"text": "That case is gone.", "opinion": opinion, "later_id": later_id}
    item = {"claimed_by": "new", "excerpts": [passage]}
    found = [(Answer("1", x, quote="case is gone"), item) for x in answers]
    assert well_supported(found) == expected


def test_a_case_named_by_both_parties_is_found_without_its_citation():
    text = "The rule of Alpha Co. v. Beta is no longer the law, and Alpha v. Beta is overruled."
    named = [Opinion("later", "majority", text)]
    [found] = excerpts(named, "800 U.S. 1", "Alpha Co. v. Beta", 4, mentions=0)
    assert "is overruled" in found.text
    assert strength(found.text, "800 U.S. 1", "Alpha Co. v. Beta") == 1
    other = [Opinion("later", "majority", "Alpha v. Gamma is overruled. Beta agreed.")]
    assert excerpts(other, "800 U.S. 1", "Alpha Co. v. Beta", 4, mentions=0) == []
