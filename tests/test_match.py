from datetime import date

import pytest

from counselrag.ingest.match import Row, cite_key, match, right_series, same_name
from counselrag.ingest.scdb import Decision


def decision(
    name="BROWN v. BOARD OF EDUCATION", us="347 U.S. 483", sct="74 S. Ct. 686", id="1953-069", **kw
):
    fields = {"decided": date(1954, 5, 17), "term": 1953, "docket": "1", "plurality": False}
    return Decision(id, name, us_cite=us, sct_cite=sct, dissent_votes=0, **(fields | kw))


def row(id, name="Brown v. Board of Education", cites=("347 U.S. 483",), **kw):
    fields = {"filed": date(1954, 5, 17), "cited_by": 10, "text_length": 1000}
    return Row(id, name, citations=cites, **(fields | kw))


@pytest.mark.parametrize("text", ["347 U.S. 483", "347 U. S. 483", " 347 US 483 "])
def test_spacing_and_dots_do_not_matter(text):
    assert cite_key(text) == (347, "US", 483)


def test_a_reporter_can_have_a_number_in_its_name():
    assert cite_key("205 L. Ed. 2d 518") == cite_key("205 L.Ed.2d 518") == (205, "LED2D", 518)
    assert cite_key("99 L. Ed. 5") == (99, "LED", 5)


@pytest.mark.parametrize("text", ["", "347 U.S. ___", "1954 U.S. LEXIS 2094x", "No. 12-3"])
def test_incomplete_citations_have_no_key(text):
    assert cite_key(text) is None


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("UNITED STATES v. MILLER", "United States v. Miller", "both"),
        ("HARVER & ANOTHER v. UNITED STATES", "Harvey v. United States", "both"),
        ("ARKANSAS v. TENNESSEE", "Arkansas v. Tennessee", "both"),
        ("UNITED STATES v. THE COMMISSIONER", "United States v. Commissioner", "both"),
        ("STATE OF WASHINGTON v. STATE OF OREGON", "Washington v. Oregon", "both"),
        ("KANSAS v. COLORADO et al. DEFENDANTS", "Kansas v. Colorado", "both"),
        ("RAILROAD COMPANY v. COLLECTOR", "Railroad Co. v. Collector", "both"),
        ("in re PENNSYLVANIA COMPANY, PETITIONER", "In Re Pennsylvania Co.", "both"),
        ("M. L. B. v. S. L. J.", "Mlb v. Slj", "both"),
        ("HUGHES v. PPL ENERGYPLUS", "Hughes v. Talen Energy Marketing, LLC", "one"),
        ("WEST VERSUS BARNES. et al.", "West v. Barnes", "both"),
        ("FIEDLER VS. CURTIS'S ADMINISTRATRIX", "Curtis's Administratrix v. Fiedler", "both"),
        ("BROWN v. THE UNITED STATES", "United States v. Brown", "both"),
        ("LAMAR, EXECUTOR, v. MICOU", "L\u00e1mar v. Micou", "both"),
        ("THE FARMERS\u2019 LOAN AND TRUST COMPANY", "The Farmers'loan and Trust Co.", "both"),
        ("MCGANN v. UNITED STATES", "Jones v. United States", "one"),
        # Real mistakes made by earlier versions of these rules.
        ("ANDERSON v. SMITH", "Illinois Central R. Co. v. Henderson Elevator Co.", "none"),
        ("VOORHEES v. JOHN T. NOYE MANUFACTURING", "Keystone Manufacturing v. Adams", "none"),
        ("PACIFIC LAND v. ELWOOD OIL COMPANY", "Riverside Oil Co. v. Hitchcock", "none"),
        ("WILLIAM DAVIDSON v. STARCHER", "Dutton v. William Plairet", "none"),
        ("BERNARDS v. JOHNSON", "Holiday v. Johnston", "none"),
        ("UNITED STATES v. ISAACS", "Isaacs v. Jonas", "none"),
        ("UNITED STATES OF AMERICA v. ALASKA", "Boy Scouts of America v. Dale", "none"),
        ("OKLAHOMA v. CASTLEBERRY", "Spencer v. South Carolina Tax Comm'n", "none"),
        ("", "", "none"),
    ],
)
def test_same_name(a, b, expected):
    assert same_name(a, b) == expected


def test_the_second_series_of_the_lawyers_edition_began_in_1956():
    cites = ["347 U.S. 483", "98 L. Ed. 2d 873", "98 L. Ed. 873"]
    assert right_series(cites, date(1954, 5, 17)) == [cites[0], cites[2], cites[2]]
    assert right_series(cites, date(1956, 10, 1)) == cites


def test_one_party_is_enough_only_with_the_same_date():
    other = {"name": "Brown v. Talen Energy"}
    found, _ = match([decision()], [row(1, **other)])
    assert (found[0].row_id, found[0].names) == (1, "one")
    found, _ = match([decision()], [row(1, filed=date(1954, 8, 1), **other)])
    assert found == []


def test_a_row_goes_to_the_decision_it_names():
    rival = decision(id="1953-070", name="BROWN v. JONES")
    found, missing = match([rival, decision()], [row(1)])
    assert [m.scdb_id for m in found] == ["1953-069"]
    assert [d.scdb_id for d in missing] == ["1953-070"]


def test_an_empty_row_is_never_chosen():
    empty = row(1, text_length=0, cited_by=50)
    found, _ = match([decision()], [empty, row(2, cited_by=0)])
    assert found[0].row_id == 2


def test_a_much_longer_text_beats_a_better_known_stub():
    found, _ = match([decision()], [row(1, text_length=90), row(2, cited_by=0, text_length=9000)])
    assert found[0].row_id == 2


def test_matches_on_either_citation():
    only_sct = row(7, cites=("74 S.Ct. 686",))
    found, missing = match([decision(us="")], [only_sct])
    assert (found[0].row_id, found[0].method, missing) == (7, "only", [])


def test_an_order_on_the_same_page_is_not_chosen():
    order = row(1, name="Smith v. Jones", cited_by=0, text_length=9000)
    found, _ = match([decision()], [order, row(2)])
    assert (found[0].row_id, found[0].method, found[0].candidates) == (2, "rules", 2)


def test_ties_go_to_the_longest_text_and_are_marked():
    found, _ = match([decision()], [row(1, text_length=4000), row(2, text_length=5000)])
    assert (found[0].row_id, found[0].method) == (2, "longest")


def test_another_case_on_the_same_page_is_refused():
    found, missing = match([decision()], [row(1, name="Smith v. Jones")])
    assert found == [] and len(missing) == 1


def test_the_same_name_on_another_page_is_not_a_match():
    # Oklahoma v. Texas was decided many times, sometimes twice on one day.
    found, _ = match([decision()], [row(3, cites=("347 U.S. 497",))])
    assert found == []


def test_a_different_year_is_kept_but_marked():
    found, _ = match([decision()], [row(1, filed=date(1960, 1, 1))])
    assert found[0].same_year is False


def test_unmatched_decisions_are_returned():
    found, missing = match([decision()], [row(1, name="Smith v. Jones", cites=("1 U.S. 1",))])
    assert found == [] and len(missing) == 1
