from datetime import date
from time import perf_counter

import pytest

from counselrag.graph.build import _is_copy, keys
from counselrag.graph.cases import CaseNode, Cases, link
from counselrag.graph.citations import find, normal_key


def full(text):
    return [(m.reporter, m.volume, m.page) for m in find(text) if m.form == "full"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Alpha v. Beta, 163 U. S. 537 (1896)", ("US", 163, 537)),
        ("Alpha v. Beta, 163 U.S., 537", ("US", 163, 537)),
        ("Alpha v. Beta, 6 Wheat. 204", ("US", 19, 204)),
        ("Alpha v. Beta, 2 Howard, 497", ("US", 43, 497)),
        ("Alpha v. Beta, 3 Otto 10", ("US", 93, 10)),
        ("Alpha v. Beta, 9 Wallace, 353", ("US", 76, 353)),
        ("Alpha v. Beta, 140 S. Ct. 1390", ("SCT", 140, 1390)),
        ("Alpha v. Beta, 35 L. Ed. 2d 147", ("LED2D", 35, 147)),
        ("Alpha v. Beta, 576 U. S. ___ (2015)", ("US", 576, None)),
        ("Alpha v. Beta, 590 U. S. ---- (2020)", ("US", 590, None)),
    ],
)
def test_all_ways_to_write_a_citation(text, expected):
    assert full(f"We said so in {text}.") == [expected]


def test_other_courts_are_not_ours():
    assert normal_key(12, "F.2d", 3) is None and normal_key(30, "Wall.", 3) is None
    assert [m.form for m in find("Alpha v. Beta, 12 F. 2d 34 (CA2 1926).")] == ["other"]


def test_a_line_may_end_inside_a_citation():
    text = "See Alpha\nv. Beta, 515\nU. S. 900, 911 (1995); 453 U.S.\n654; 9\nWallace 353."
    found = find(text)
    assert [m.page for m in found] == [900, 654, 353] and found[0].name == "See Alpha v. Beta"
    assert text[found[0].start : found[0].end] == "515\nU. S. 900"


def test_extra_spaces_do_not_matter_and_positions_stay_true():
    text = "One.\n\nTwo  words \n see Alpha   v. Beta, 556  U. S.\n 303, and 5  U. S.\n\n7."
    (mention,) = [m for m in find(text) if m.form == "full"]
    assert text[mention.start : mention.end] == "556  U. S.\n 303"
    assert (mention.page, mention.name) == (303, "Alpha v. Beta")


def test_a_page_may_end_inside_a_citation():
    text = "Alpha v. Beta, 505 U. S.\n\n144, 156 (1992); 146\n\nU. S. 370. In the U. S.\n\n7, we"
    found = [m for m in find(text) if m.form == "full"]
    assert [(m.volume, m.page) for m in found] == [(505, 144), (146, 370)]
    assert text[found[0].start :].startswith("505 U. S.\n\n144")


def test_a_name_belongs_to_the_citation_right_after_it():
    text = (
        "Perry v. Torrence, 8 Ohio, 524. Passenger Cases, 7 Howard, 447; The Venice, 2 Wallace, 276"
    )
    assert [(m.page, m.name) for m in find(text)] == [(447, ""), (276, "The Venice")]


def test_early_decisions_are_longer_in_print_than_in_our_texts():
    old = CaseNode("old", "ALPHA v. BETA", date(1840, 1, 1), (("US", 39, 100),), size=7000)
    new = CaseNode("new", "GAMMA v. DELTA", date(1940, 1, 1), (("US", 310, 100),), size=7000)
    cases = Cases([old, new])
    for text, found in (("14 Pet. 120", "old"), ("14 Pet. 130", None), ("310 U. S. 120", None)):
        (mention,) = find(text)
        assert cases.find(mention, date(1950, 1, 1))[0] == found


def test_a_note_number_on_its_own_line_is_not_a_volume():
    found = find("1 Wallace, 175.\n\n3\nId. 384.\n\n4\nId. 83.")
    assert [(m.volume, m.page) for m in found] == [(68, 175), (68, 384), (68, 83)]
    assert [m.volume for m in find("1 Wallace, 175; 3\nId. 384.")] == [68, 70]


def test_odd_input_is_harmless_and_quick():
    assert find("") == find(" \n") == []
    started = perf_counter()
    assert find("See 5" + "\n" * 20_000 + "end" + " " * 20_000 + "\n") == []
    assert perf_counter() - started < 5


def test_footnote_numbers_are_not_an_old_style_citation():
    old, new = "Alpha v. Beta, 163 U. S. 537. ", "Alpha v. Beta, 563 U. S. 537. "
    assert [m.form for m in find(old + "71 Ibid. 72 Post, at 12.")] == ["full", "full"]
    assert "full" not in [m.form for m in find(new + "71 Ibid. 72 Post, at 12.")[1:]]


def test_an_old_id_with_a_volume_is_another_decision():
    found = find("Alpha v. Beta, 2 How. 497; Gamma v. Delta, 18 Id. 30.")
    assert [(m.volume, m.page) for m in found] == [(43, 497), (59, 30)]
    assert found[1].name == "Gamma v. Delta"


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("See Alpha & Co. v. Beta, 163 U. S. 537", "See Alpha & Co. v. Beta"),
        ("in Alpha v. Beta (No. 362) 163 U. S. 537", "Alpha v. Beta"),
        ("as in Alpha v. Beta, supra, 163 U. S. 537", "Alpha v. Beta"),
        ("(quoting Department of Alpha v. Beta, 163 U. S. 537", "Department of Alpha v. Beta"),
        ("in Alpha et al. v. Beta et al., 163 U. S. 537", "Alpha et al. v. Beta"),
        ("Ex parte Alpha, 163 U. S. 537", "Ex parte Alpha"),
        ("as Alpha said. 163 U. S. 537", ""),
        ("at Eta v. Theta, 16 Ct. Cls. 9, and Alpha v. Beta, 163 U. S. 537", "Alpha v. Beta"),
        ("past Eta v. Theta, infra. In Alpha v. Beta, 163 U. S. 537", "In Alpha v. Beta"),
    ],
)
def test_the_name_before_a_citation(text, name):
    assert [m.name for m in find(f"We look {text}.") if m.form == "full"] == [name]


def test_an_id_after_an_unknown_book_is_not_ours():
    found = find("Alpha v. Beta, 9 Wallace, 353; Eta v. Theta, 2 Ellis & Blackburne, 7; 5 Id. 12.")
    assert [m.form for m in found] == ["full", "other"]


def test_names_and_years_belong_to_their_own_citation():
    one, two = find("Alpha v. Beta, 392 U. S. 1. That was all. Id., at 5. 393 U. S. 7 (1969).")[::2]
    assert (one.name, one.year) == ("Alpha v. Beta", None)
    assert (two.name, two.year) == ("", 1969)


def test_a_second_reporter_repeats_the_decision():
    found = find("Alpha v. Beta, 410 U.S. 113, 93 S. Ct. 705, 35 L. Ed. 2d 147 (1973).")
    assert [m.parallel for m in found] == [False, True, True]
    assert {m.name for m in found} == {"Alpha v. Beta"}


def node(case_id, name, year, *cites, listed=True):
    return CaseNode(case_id, name, date(year, 1, 1), keys(list(cites)), listed)


CASES = Cases([
    node("a", "ALPHA v. BETA", 1896, "163 U.S. 537", "16 S. Ct. 1138"),
    CaseNode("b", "GAMMA v. DELTA", date(1896, 1, 1), (("US", 163, 600),), size=12_000),
    node("c", "EPSILON v. ZETA", 1896, "163 U.S. 700"),
    node("d", "OMEGA v. SIGMA", 1896, "163 U.S. 700"),
    node("n", "ALPHA v. NATIONAL LABOR RELATIONS BOARD", 1896, "163 U.S. 800"),
    node("u", "UNITED STATES v. RHO", 1896, "163 U.S. 950"),
    node("i", "in re IOTA", 1896, "163 U.S. 990"),
    node("e", "THETA v. KAPPA", 2015, "576 U.S. 1"),
    node("f", "LAMBDA v. KAPPA", 2015, "576 U.S. 90"),
    node("o", "Order v. Order", 1896, "163 U.S. 537", listed=False),
])  # fmt: skip


def links(text, year=2018):
    return [(x.case_id, x.how) for x in link(find(text), CASES, "z", date(year, 1, 1))]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("See Alpha v. Beta, 163 U. S. 537.", ("a", "page and name")),
        ("See 163 U. S. 537.", ("a", "page")),
        ("See Omega v. Sigma, 163 U. S. 700.", ("d", "page and name")),
        ("See 163 U. S. 700.", (None, "several there")),
        ("See Order v. Order, 163 U. S. 537.", ("o", "page and name")),
        ("See Order v. Someone, 163 U. S. 537.", (None, "page, other name")),
        ("Certiorari denied, 163 U. S. 604.", (None, "an order")),
        ("On certiorari, 163 U. S. 537, we held so.", ("a", "page")),
        ("Certiorari denied, cf. Alpha v. Beta, 163 U. S. 537.", ("a", "page and name")),
        ("See Alpha v. NLRB, 163 U. S. 800.", ("n", "page and name")),
        ("We granted certiorari. 163 U. S. 900.", (None, "an order")),
        ("See 163 U. S. 604.", ("b", "inside")),
        ("See United States v. Other, 163 U. S. 953.", (None, "not found")),
        ("See 163 U. S. 640.", (None, "not found")),  # too far for so short a text
        ("See Theta v. Kappa, 575 U. S. ___ (2015).", ("e", "year and name")),
        ("See Alpha v. Beta, 163 U. S. 540.", ("a", "inside and name")),
        ("See Alpha v. Beta, 163 U. S. 731.", ("a", "volume and name")),  # a misprint
        ("See Theta v. Kappa, 576 U. S. ___ (2015).", ("e", "volume and name")),
        ("See Nobody v. Kappa, 576 U. S. ___ (2015).", (None, "not found")),
        ("See Someone v. Else, 163 U. S. 600.", (None, "page, other name")),
        ("See In re Epsilon, 163 U. S. 600.", (None, "page, other name")),
        ("See In re Iota, 163 U. S. 600.", ("i", "volume and name")),
        ("See In re Iotta, 163 U. S. 600.", (None, "page, other name")),
        ("See The Nickname Cases, 163 U. S. 600.", ("b", "page")),
        ("See The Nickname Cases, 163 U. S. 604.", ("b", "inside")),
        ("See United States v. Else, 163 U. S. 950.", ("u", "page and common name")),
        ("Cert. denied, Order v. Order, 163 U. S. 537.", (None, "an order")),
        ("Cert. denied, United States v. Else, 163 U. S. 950.", (None, "an order")),
    ],
)
def test_how_a_citation_is_matched(text, expected):
    assert links(text) == [expected]


def test_a_decision_cannot_be_cited_before_it_exists():
    for text in ("576 U. S. 1.", "576 U. S. 1 (2015).", "900 U. S. 1 (2015)."):
        assert links("See Theta v. Kappa, " + text, year=2013) == [(None, "not found")]


def test_a_list_of_orders_has_only_orders():
    assert [how for _, how in links("Certiorari granted, 163 U. S. 604; 163 U. S. 605.")] == [
        "an order", "an order",
    ]  # fmt: skip


def test_a_second_copy_of_a_decision_is_left_out():
    listed = {key: [CASES.by_id["a"]] for key in CASES.by_id["a"].keys}
    same = node("x", "Alpha v. Beta", 1896, "163 U.S. 537", listed=False)
    short = node("x", "Alpha v. Else", 1896, "163 U.S. 537", listed=False)
    later = node("x", "Alpha v. Beta", 1899, "163 U.S. 537", listed=False)
    assert _is_copy(same, 100, listed) and _is_copy(short, 9000, listed)
    assert not _is_copy(short, 100, listed) and not _is_copy(later, 9000, listed)


def test_short_forms_look_back():
    text = (
        "Alpha v. Beta, 163 U. S. 537, and Gamma v. Delta, 163 U. S. 600. See 163 U. S., at 541. "
        "Id., at 542. Gamma, supra, at 601. Unknown, supra. Alpha v. Beta, 12 F. 2d 34. Id., at 5."
    )
    assert [case for case, _ in links(text)] == ["a", "b", "a", "a", "b", None, None, None]


def test_supra_means_the_latest_case_with_that_name():
    text = "Theta v. Kappa, 576 U. S. 1. Lambda v. Kappa, 576 U. S. 90. Kappa, supra, at 92."
    assert links(text)[2] == ("f", "supra")


def test_supra_prefers_the_case_that_fits_the_whole_name():
    text = "Theta v. Kappa, 576 U. S. 1. Lambda v. Kappa, 576 U. S. 90. Theta v. Kappa, supra."
    first, _, back = links(text)
    assert back == (first[0], "supra")


def test_an_old_id_can_name_another_page_of_the_volume():
    assert links("Alpha v. Beta, 163 U. S. 537; Gamma v. Delta, Id. 600.")[1] == (
        "b", "page and name",
    )  # fmt: skip
    assert links("Alpha v. Beta, 163 U. S. 537. Id. 600.")[1] == ("b", "page")
    assert links("Alpha v. Beta, 163 U. S. 537; Some v. Else, id. 350.")[1][0] is None
    assert links("Alpha v. Beta, 163 U. S. 537. The witness said so. Id. 600.")[1] == ("a", "id")


def test_an_unknown_page_beside_a_known_one_is_the_same_case():
    assert links("Alpha v. Beta, 163 U. S. 537, 99 L. Ed. 5.")[1] == ("a", "beside another")


def test_a_short_form_without_a_page_needs_one_candidate():
    first = "Theta v. Kappa, 576 U. S. ___ (2015). "
    assert links(first + "See 576 U. S., at ___.")[1] == ("e", "short form")
    both = first + "Lambda v. Kappa, 576 U. S. ___ (2015). "
    assert links(both + "See 576 U. S., at ___.")[2][0] is None


def test_an_opinion_does_not_cite_its_own_case():
    found = link(find("Alpha v. Beta, 163 U. S. 537."), CASES, "a", date(1897, 1, 1))
    assert [(x.case_id, x.how) for x in found] == [(None, "itself")]
