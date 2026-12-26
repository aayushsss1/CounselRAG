"""The graph tools, on the ten invented decisions of ``test_graph_store``."""

import json
from datetime import date

import pytest
from test_graph_store import CASES, LATER, OPINIONS, OWN, UNNAMED, load, write

from counselrag.graph.tools import RESULTS, UNKNOWN_TYPE, GraphTools, _places, as_json


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    write(data, [OWN, LATER, UNNAMED])
    return GraphTools(load(data))


def ids(answer):
    return [x.case_id for x in answer.results]


def test_it_works_without_overrulings(tmp_path):
    write(tmp_path)
    tools = GraphTools(load(tmp_path))
    assert tools.citing_cases("a")[0].total == 6
    # An empty answer would look like "never overruled".
    with pytest.raises(RuntimeError, match="without overruling records"):
        tools.overruling_records("a")


@pytest.mark.parametrize(
    ("text", "case_id", "found_by"),
    [
        ("716 S. Ct. 1138", "a", "citation"),
        ("735 L. Ed. 2d 147", "e", "citation"),
        ("Beta v. Alpha, 735 L.Ed.2d 147 (1930)", "e", "citation and name"),
        ("770 U.S. 10", "b", "citation"),
        ("770 us 10", "b", "citation"),
        ("770 U. S., 10, 14 (1910)", "b", "citation"),
        ("Gamma v. Delta Co., 770 U.S. 10 (1910)", "b", "citation and name"),
        ("gamma v delta, 770 us 10, 14", "b", "citation and name"),
        ("Gamma, 770 U.S. 10", "b", "citation and one party"),
        ("Omega v. Sigma, 770 U.S. 10", "b", "citation, but another name"),
        ("Order v. Nobody, 763 U.S. 537", "cl:9", "citation and name"),
        ("763 U.S. 537", "a", "citation"),  # SCDB lists it, and the order on the page is not
        ("Alpha v. Beta", "a", "name"),
        ("Beta v. Alpha", "e", "name"),
        ("Alpha v. Beta (1930)", "e", "name, parties swapped"),
        ("Omega v. Sigma, 795 U.S. ___ (1940)", "f", "name"),
        ("Kappa v. NLRB", "g", "name"),
        ("Kappa v. Natl. Lab. Rel. Bd.", "g", "part of the name"),
        ("Rhombus", "h", "part of the name"),
        ("Rombus v. Lamda", "h", "similar name"),
    ],
)
def test_ways_to_ask_for_a_case(tools, text, case_id, found_by):
    [found] = tools.find_case(text)
    assert (found.candidates[0].case_id, found.candidates[0].found_by) == (case_id, found_by)


def test_a_candidate_has_its_own_citation_and_year(tools):
    names = ["Epsilon v. Zeta", "Epsilon v. Theta", "Rhombus"]
    c, d, h = (found.candidates[0] for found in tools.find_case(names))
    assert (c.citation, c.year) == ("780 U.S. 1", 1920)
    assert d.citation == "780 U.S. 3"  # the shared row has both citations
    assert h.citation is None


@pytest.mark.parametrize("text", ["", "Xylophone v. Quagmire", "712 F.2d 34"])
def test_no_candidate_is_better_than_a_wrong_one(tools, text):
    [found] = tools.find_case(text)
    assert found.candidates == [] and found.notes == ["No decision in the collection fits."]


def test_an_unknown_citation_is_said_even_if_the_name_fits(tools):
    [found] = tools.find_case("Omega v. Sigma, 795 U.S. 6")
    assert [x.case_id for x in found.candidates] == ["f"]
    assert found.notes == ["No decision in the collection is known by this citation."]


def test_citing_cases_are_ranked_and_a_shared_text_counts_once(tools):
    [answer] = tools.citing_cases("a")
    assert ids(answer) == ["c", "b", "h", "g", "f", "e"] and answer.total == 6
    assert answer.results[0].reported_with == ["d"]
    assert [(x.type, x.author, x.times, x.how) for x in answer.results[1].opinions] == [
        ("majority", "Iota", 1, "page and name"), ("dissent", "Chi", 2, "page and name"),
    ]  # fmt: skip


def test_dates_leave_out_the_day_itself(tools):
    def between(after, before):
        return ids(tools.citing_cases("a", after=after, before=before)[0])

    assert between("1910-03-01", "1940-03-01") == ["c", "e"]
    assert between(date(1910, 2, 28), date(1940, 3, 2)) == ["c", "b", "f", "e"]
    # The second of two decisions reported together came a week later.
    assert tools.citing_cases("a", before="1920-03-05")[0].results[0].reported_with == []


def test_opinions_of_unknown_type_are_reported_not_guessed(tools):
    [answer] = tools.citing_cases("a", "majority")
    assert ids(answer) == ["c", "h", "e", "b"]
    assert answer.notes == ["Citing opinions left out because their type is unknown: 1."]
    [entry] = [x for x in tools.citing_cases("a")[0].results if x.case_id == "f"]
    assert entry.opinions[0].type == UNKNOWN_TYPE
    with pytest.raises(ValueError, match="must be one of majority"):
        tools.citing_cases("a", "lead")


def test_cited_cases(tools):
    e, i, wrong = tools.cited_cases(["e", "i", "zz"])
    assert ids(e) == ["b", "a", "cl:9"]
    assert (i.total, i.notes) == (
        0, ["The collection does not have its text, so what it cites is unknown."],
    )  # fmt: skip
    assert (wrong.name, wrong.notes) == (None, ["No case has this id."])
    assert ids(tools.cited_cases("b", "dissent")[0]) == ["a"]


def test_an_overruling_joins_both_signals(tools):
    [answer] = tools.overruling_records("a")
    [record] = answer.results
    assert (record.case_id, record.decided, record.citation) == ("e", "1930-03-01", "790 U.S. 5")
    assert record.scope == "part"  # the decision's own words count more than a later description
    assert [(x.signal, x.case_id, x.opinion_type) for x in record.evidence] == [
        ("own words", "e", "majority"), ("later opinion", "f", UNKNOWN_TYPE),
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("as_of", "decisions"), [("1930-02-28", []), ("1930-03-01", ["e"]), ("1940-03-01", ["e"])]
)
def test_the_date_of_the_overruling_decides(tools, as_of, decisions):
    [answer] = tools.overruling_records("a", as_of=as_of)
    assert ids(answer) == decisions and answer.total == len(decisions) and answer.notes == []
    for record in answer.results:
        assert [x.decided for x in record.evidence] == ["1930-03-01", "1940-03-01"]
        assert not record.reported_later


def test_an_overruling_reported_later_still_counts(tmp_path):
    write(tmp_path, [LATER])
    tools = GraphTools(load(tmp_path))
    [record] = tools.overruling_records("a", as_of="1935-01-01")[0].results
    assert (record.case_id, record.scope, record.reported_later) == ("e", "whole", True)
    assert [(x.signal, x.decided) for x in record.evidence] == [("later opinion", "1940-03-01")]
    assert not tools.overruling_records("a", as_of="1940-03-01")[0].results[0].reported_later
    [before] = tools.overruling_records("a", as_of="1930-02-28")
    assert (before.total, before.results, before.notes) == (0, [], [])


def test_passages_from_before_the_date_come_first(tmp_path):
    surer = LATER | {"opinion_id": "h/0", "confidence": 1.0}
    write(tmp_path, [surer, LATER])
    [record] = GraphTools(load(tmp_path)).overruling_records("a", as_of="1950-01-01")[0].results
    assert [x.case_id for x in record.evidence] == ["f", "h"]


def test_an_overruling_by_an_unnamed_decision_has_no_date(tools):
    unknown = "An opinion says it was overruled, but not by which decision, so the date is unknown."
    [answer] = tools.overruling_records("b", as_of="1950-03-01")
    assert [(x.case_id, x.decided, x.reported_later) for x in answer.results] == [
        (None, None, False)
    ]
    assert answer.notes == [unknown]
    [earlier] = tools.overruling_records("b", as_of="1949-01-01")
    assert earlier.results[0].reported_later and earlier.notes == [
        unknown,
        "That opinion is from after the date asked about, so it may not have happened by then.",
    ]


def test_an_unnamed_overruling_does_not_hint_at_one_after_the_date(tmp_path):
    named = OWN | {"overruled": "b", "overruling": "g", "opinion_id": "g/0"}
    write(tmp_path, [named, UNNAMED | {"opinion_id": "h/0"}])
    tools = GraphTools(load(tmp_path))
    [before] = tools.overruling_records("b", as_of="1949-01-01")
    assert (before.total, before.results, before.notes) == (0, [], [])
    assert ids(tools.overruling_records("b", as_of="1950-03-01")[0]) == ["g", None]


def test_a_date_after_the_end_of_the_collection_is_said(tools):
    note = ["The collection ends on 2020-07-31. Anything later is unknown."]
    assert tools.overruling_records("a", as_of="2022-01-01")[0].notes == note
    assert tools.citing_cases("a", before="2022-01-01")[0].notes == note
    assert tools.overruling_records("a", as_of="2020-07-31")[0].notes == []


def test_long_lists_are_cut_and_counted(tmp_path):
    count = RESULTS + 5
    more = [(f"m{n}", f"MU v. NU {n}", date(1970, 1, 1), True, [], 100 + n) for n in range(count)]
    opinions = [(f"m{n}/0", f"m{n}", "majority", "") for n in range(count)]
    cites = [(f"m{n}/0", "a", 1) for n in range(count)] + [("m0/0", "b", 1)]
    write(tmp_path, cases=CASES + more, opinions=OPINIONS + opinions, cites=cites)
    a, b = GraphTools(load(tmp_path)).citing_cases(["a", "b", "a"])
    assert (a.total, len(a.results)) == (count, RESULTS - 1)
    assert (b.total, len(b.results)) == (1, 1)


def test_places_are_divided_fairly():
    assert _places([30, 3, 30]) == [9, 3, 8] and _places([4, 0]) == [4, 0]
    assert sum(_places([1] * 30)) == RESULTS


def test_json_is_short_and_loses_nothing(tools):
    [found, nobody] = json.loads(as_json(tools.find_case(["Rhombus", "Xylophone v. Quagmire"])))
    assert found["candidates"] == [
        {"case_id": "h", "name": "RHOMBUS v. LAMBDA", "year": 2019, "found_by": "part of the name"}
    ]  # its citation is not known
    assert nobody["notes"] and "candidates" not in nobody
    [first, second] = json.loads(as_json(tools.citing_cases(["a", "b"])))
    assert all("name" in x for x in first["results"])
    assert second["results"][0]["case_id"] == "e" and "name" not in second["results"][0]
    [none] = json.loads(as_json(tools.overruling_records("h")))
    assert none == {"case_id": "h", "name": "RHOMBUS v. LAMBDA", "total": 0}
    [record] = json.loads(as_json(tools.overruling_records("a")))[0]["results"]
    assert record["name"] == "BETA v. ALPHA" and "name" not in record["evidence"][0]
