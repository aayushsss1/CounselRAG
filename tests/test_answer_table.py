"""Uses invented entries, and real ones only if they are in the development set."""

from counselrag.ingest.official_table import find_table, parse_table

FIRST = """TABLE OF SUPREME COURT DECISIONS
OVERRULED BY SUBSEQUENT DECISION
Overruling
Decision
Year of
Overruling
Decision
Overruled
Decision(s)
Year(s) of
Overruled
Decision(s)
Hudson v. United States,
522 U.S. 93 (1997)
1997 United States v. Halper,
490 U.S. 435 (1989)
1989
Alpha v. Beta Railway
Co., 790 U.S. (23 Wall.) 10 (1875)
1875 Gamma v. Delta, 709U.S.(5Cr.)61(1809);
Epsilon v. Zeta, 707 U.S. (3 Cr.) 267 (1806)
1809
1806
continues
TABLE OF OVERRULED DECISIONS
2437"""
SECOND = """TABLE OF SUPREME COURT DECISIONS OVERRULED BY SUBSEQUENT DECISIONS
Eta v. Theta,
926 U.S. 172 (1999)
1999 Iota v. Kappa,
863 U.S. 504 (1896)
(in part)
1896
Lambda v. Mu,
719 U.S. 103 (1943)
(re-argument)
1943 Nu v. Xi,
716 U.S. 584 (1942)
1942
Omicron v. Pi,
No. 18-1234 (U.S. June 1, 2019)
2019 Rho v. Sigma,
840 U.S. 410 (1979)
1979
2438"""
NEXT = "TABLE OF LAWS HELD UNCONSTITUTIONAL IN WHOLE OR IN PART BY THE SUPREME COURT\n..."


def rows():
    # A title in the contents list or in running text must not count as the table.
    contents = "TABLE OF CONTENTS\n" + "x" * 300 + FIRST[:80]
    return parse_table(find_table([contents, FIRST, SECOND, NEXT]))


def test_each_row_pairs_an_overruling_decision_with_what_it_overruled():
    found = [
        (r.overruling.cite or r.overruling.docket, [o.cite for o in r.overruled]) for r in rows()
    ]
    assert found == [
        ("522 U.S. 93", ["490 U.S. 435"]),
        ("790 U.S. 10", ["709 U.S. 61", "707 U.S. 267"]),
        ("926 U.S. 172", ["863 U.S. 504"]),
        ("719 U.S. 103", ["716 U.S. 584"]),
        ("18-1234", ["840 U.S. 410"]),
    ]


def test_names_are_free_of_years_notes_and_page_furniture():
    names = [listed.name for row in rows() for listed in (row.overruling, *row.overruled)]
    assert names == [
        "Hudson v. United States",
        "United States v. Halper",
        "Alpha v. Beta Railway Co.",
        "Gamma v. Delta",
        "Epsilon v. Zeta",
        "Eta v. Theta",
        "Iota v. Kappa",
        "Lambda v. Mu",
        "Nu v. Xi",
        "Omicron v. Pi",
        "Rho v. Sigma",
    ]


def test_partial_overruling_is_recorded_on_the_overruled_case_only():
    partial = [
        listed.name for r in rows() for listed in (r.overruling, *r.overruled) if listed.in_part
    ]
    assert partial == ["Iota v. Kappa"]


def test_years_come_from_the_citation():
    assert [(r.overruling.year, [o.year for o in r.overruled]) for r in rows()][-1] == (
        2019,
        [1979],
    )
