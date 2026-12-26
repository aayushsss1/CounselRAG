import bz2
import json
import subprocess
from datetime import date
from pathlib import Path

import pytest

from counselrag.demo.build import case_lines, moved, order_lines, overruled_list, split
from counselrag.demo.volumes import courtlistener, decisions_in, merge, table_of_cases
from counselrag.ingest.official_table import Listed, Row

DAY = date(1954, 5, 17)
WEB = Path(__file__).parents[1] / "web"


def test_a_decision_is_one_line_for_each_page():
    cites = ["74 S. Ct. 686", "98 L. Ed. 2d 873", "347 U.S. 483", "1954 U.S. LEXIS 2094"]
    assert case_lines([("Brown  v. Board | Co.", DAY, cites)]) == [
        "347 483|1954-05-17|74S686 98L873|Brown v. Board Co."
    ]
    # The second series of the Lawyers' Edition began in October 1956.
    later = case_lines([("A v. B", date(1956, 10, 15), ["1 L. Ed. 2d 1"])])
    assert later == ["|1956-10-15|1M1|A v. B"]
    assert case_lines([("A v. B", 2014, ["574 U.S. 9"])]) == ["574 9|2014||A v. B"]
    assert case_lines([("A v. B", DAY, ["5 L. Ed. 7"])]) == ["|1954-05-17|5L7|A v. B"]
    # Volume 740 of the U.S. Reports does not exist, and neither citation here is of a decision.
    assert case_lines([("A v. B", DAY, ["740 U.S. 41"]), ("C v. D", DAY, ["1954 WL 7"])]) == []


def test_orders_are_written_as_steps():
    assert order_lines({(535, 1096), (535, 1097), (535, 1100), (2, 5)}) == ["2 5", "535 1096 1 3"]


def test_a_row_is_a_decision_if_it_was_cited_or_opens_a_recent_volume():
    rows = [
        (1, "Cited v. X", DAY, ["347 U.S. 1"], True),
        (2, "Order v. X", DAY, ["347 U.S. 901"], False),
        (3, "Recent v. X", date(2020, 4, 20), [], False),
        (4, "Recent Order v. X", date(2019, 4, 20), [], False),
    ]
    decisions, pages = split(rows, {3: ["590 U.S. 83"], 4: ["587 U.S. 950"]})
    assert [x[0] for x in decisions] == ["Cited v. X", "Recent v. X"]
    assert pages == {(347, 901), (587, 950)}


def test_a_notice_replaces_the_table_only_where_it_says_so():
    table = [
        Row(Listed("Late v. X", "461 U.S. 9", 1983), (Listed("Old v. X", "163 U.S. 5", 1896),)),
        Row(Listed("New v. X", "", 2022, docket="19-1"), (Listed("Mid v. X", "9 U.S. 5", 1805),)),
    ]
    notice = {"cite": "163 U.S. 5", "name": "Old v. X", "by": "First v. X", "replaces": 1983}
    found = overruled_list(table, [notice])
    assert [(x["cite"], x["by"]) for x in found] == [
        ("9 U.S. 5", "New v. X"), ("163 U.S. 5", "First v. X")
    ]  # fmt: skip
    assert found[0]["by_cite"] == "No. 19-1" and "replaces" not in found[1]


def test_a_misprinted_page_is_listed_again_with_the_right_one():
    decisions = [
        ("Old Co. v. Baker", date(1896, 5, 18), ["163 U.S. 50"]),
        ("Carter v. Dunn", date(1896, 5, 18), ["163 U.S. 5"]),
        ("Same v. Same", date(1897, 1, 4), ["164 U.S. 1"]),
        ("Same v. Same", date(1897, 1, 4), ["164 U.S. 9"]),
    ]
    old = {"cite": "163 U.S. 5", "name": "Old Company v. Baker", "decided": 1896}
    right = {"cite": "163 U.S. 5", "name": "Carter v. Dunn", "decided": 1896}
    unclear = {"cite": "164 U.S. 5", "name": "Same v. Same", "decided": 1897}
    nowhere = {"cite": "163 U.S. 5", "name": "Old Company v. Baker", "decided": 1890}
    found = moved([old, right, unclear, nowhere], decisions)
    assert found == [{**old, "cite": "163 U.S. 50", "printed": "163 U.S. 5"}]


def test_the_table_of_cases_in_a_volume():
    pages = [
        "Title",
        "TABLE OF CASES REPORTED \nNote: Cases before page 801 are decisions.\nPage\n"
        "Carman; Carroll v. . . . . . 13\nCarroll v. Carman . . . . 13\n"
        "Doe v. Roe . . . . 883,1043\nA Very Long Name of a Company, Inc. v.\nMore . . . 21\n",
        "vi TABLE OF CASES REPORTED\nxix\nPage\nTeva USA v. Sandoz Inc. . . . . 318",
    ]
    found = table_of_cases(pages)
    assert ("Carroll v. Carman", 13) in found and ("Doe v. Roe", 1043) in found
    assert ("A Very Long Name of a Company, Inc. v. More", 21) in found
    assert [x[2] for x in decisions_in(found, 574)] == [
        "574 U.S. 13",
        "574 U.S. 21",
        "574 U.S. 318",
    ]


def test_recent_decisions_get_all_their_citations_and_appear_once():
    decisions = [
        ("Brown v. Board", DAY, ["347 U.S. 483"]),
        ("Carroll v. Carman", date(2014, 11, 10), ["135 S. Ct. 348"]),
        ("Riley v. Cal. United States", date(2014, 6, 25), ["134 S. Ct. 2473"]),
        ("Horne v. Department of Agriculture", date(2015, 6, 22), ["576 U.S. 351"]),
        ("Abramski v. United States", date(2014, 6, 16), ["134 S. Ct. 2259", "2014 U.S. LEXIS 1"]),
        ("Horne v. Dept. of Agriculture", date(2015, 6, 22), ["135 S. Ct. 2419"]),
    ]
    more = [
        ("Carroll v. Carman", date(2014, 10, 1), "574 U.S. 13"),
        ("Riley v. California", date(2014, 6, 1), "573 U.S. 373"),
        ("Unknown v. Case", date(2014, 10, 1), "574 U.S. 99"),
        ("Abramski v. United States", date(2014, 6, 1), "573 U.S. 169"),
        ("Horne v. USDA", date(2015, 6, 22), "576 U.S. 351"),  # known already
    ]
    found = {name: (day, cites) for name, day, cites in merge(decisions, more)}
    assert len(found) == 6
    assert "573 U.S. 169" in found["Abramski v. United States"][1]
    assert found["Carroll v. Carman"][1] == ["135 S. Ct. 348", "574 U.S. 13"]
    assert found["Riley v. California"] == (date(2014, 6, 25), ["134 S. Ct. 2473", "573 U.S. 373"])
    assert found["Unknown v. Case"] == (2014, ["574 U.S. 99"])
    assert found["Horne v. Department of Agriculture"][1] == ["135 S. Ct. 2419", "576 U.S. 351"]


def test_the_citation_table_is_read_for_recent_volumes_only(tmp_path):
    file = tmp_path / "citations.csv.bz2"
    rows = [
        "id,volume,reporter,page,type,cluster_id,date_created,date_modified",
        '"1","576","U.S.","644","1","7","x","y"',
        '"2","347","U.S.","483","1","7","x","y"',
        '"3","576","OK","644","1","7","x","y"',
        '"4","577","U.S.","5","1","8","x","y"',
    ]
    file.write_bytes(bz2.compress("\n".join(rows).encode()))
    assert courtlistener(file, {7}) == {7: ["576 U.S. 644"]}


def test_every_notice_has_its_evidence():
    for x in json.loads((WEB / "notices.json").read_text("utf-8")):
        assert x["quote"] and x["url"].startswith("https://") and x["decided"] < x["year"]
        assert x.keys() <= {"cite", "name", "decided", "by", "by_cite", "year", "part", "kind",
                            "quote", "url", "note", "replaces"}  # fmt: skip


def test_the_list_of_overruled_decisions_is_not_in_the_repository():
    """It holds answers of the test part, which whoever writes the extractor must not see."""
    done = subprocess.run(
        ["git", "ls-files", "web/data"], cwd=WEB.parent, capture_output=True, text=True, check=False
    )
    if done.returncode:
        pytest.skip("not a git folder")
    assert done.stdout == ""
