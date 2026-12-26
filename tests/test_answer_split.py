from datetime import date

from counselrag.evals.key import Case, Finder, build_entries, divide, is_mentioned, seen_groups
from counselrag.ingest.official_table import Listed, Row

CASES = [
    Case("1900-001", "ALPHA v. BETA", date(1900, 1, 2), "800 U.S. 1"),
    Case("1910-001", "GAMMA v. DELTA", date(1910, 1, 2), "810 U.S. 1"),
    Case("1920-001", "EPSILON v. ZETA", date(1920, 1, 2), "820 U.S. 1"),
    Case("1930-001", "ETA v. THETA", date(1930, 1, 2), "830 U.S. 1"),
    Case("1930-002", "IOTA v. KAPPA", date(1930, 1, 2), "830 U.S. 1"),
    Case("2018-001", "OMICRON v. PI", date(2019, 6, 1), "", "18-1234"),
]
CUTOFF = date(2020, 7, 31)


def listed(name, cite, year, **more):
    return Listed(name, cite, year, **more)


def entries(*rows):
    return build_entries([Row(a, tuple(b)) for a, b in rows], Finder(CASES), CUTOFF)


def test_a_shared_page_is_settled_by_name_and_a_missing_page_by_docket():
    finder = Finder(CASES)
    assert finder.find(listed("Iota v. Kappa", "830 U.S. 1", 1930)).case_id == "1930-002"
    assert finder.find(listed("Omicron v. Pi", "", 2019, docket="18-1234")).case_id == "2018-001"
    assert finder.find(listed("Someone v. Else", "", 2019, docket="18-1234")) is None
    assert finder.find(listed("Someone v. Else", "830 U.S. 1", 1930)) is None


def test_one_entry_per_overruled_case_with_every_overruling_decision():
    old = listed("Alpha v. Beta", "800 U.S. 1", 1900, in_part=True)
    [entry] = entries(
        (listed("Gamma v. Delta", "810 U.S. 1", 1910), [old]),
        (
            listed("Epsilon v. Zeta", "820 U.S. 1", 1920),
            [listed("Alpha v. Beta", "800 U.S. 1", 1900)],
        ),
    )
    assert entry.by == ("1910-001", "1920-001") and entry.by_years == (1910, 1920)
    assert not entry.in_part  # one of the two overruled all of it


def test_overrulings_after_the_cutoff_are_left_out():
    late = listed("Late v. Case", "", 2021, docket="20-1")
    assert entries((late, [listed("Alpha v. Beta", "800 U.S. 1", 1900)])) == []


def test_groups_join_cases_through_shared_and_chained_overrulings():
    found = entries(
        (
            listed("Gamma v. Delta", "810 U.S. 1", 1910),
            [listed("Alpha v. Beta", "800 U.S. 1", 1900)],
        ),
        (
            listed("Epsilon v. Zeta", "820 U.S. 1", 1920),
            [listed("Gamma v. Delta", "810 U.S. 1", 1910)],
        ),
        (
            listed("Omicron v. Pi", "", 2019, docket="18-1234"),
            [listed("Eta v. Theta", "830 U.S. 1", 1930)],
        ),
    )
    group = {e.case_id: e.group for e in found}
    assert group["1900-001"] == group["1910-001"] != group["1930-001"]


def test_a_group_is_seen_if_any_of_its_cases_is_named_or_cited():
    found = entries(
        (
            listed("Gamma v. Delta", "810 U.S. 1", 1910),
            [listed("Alpha v. Beta", "800 U.S. 1", 1900)],
        ),
        (
            listed("Omicron v. Pi", "", 2019, docket="18-1234"),
            [listed("Eta v. Theta", "830 U.S. 1", 1930)],
        ),
    )
    assert seen_groups(found, set(), ["as in *Gamma v. Delta*"]) == {"g-800-1"}
    assert seen_groups(found, {"830 U.S. 1"}, []) == {"g-830-1"}
    assert seen_groups(found, set(), ["see 830 U.S. 1, 5"]) == {"g-830-1"}
    assert seen_groups(found, set(), ["see 830 U.S. 15"]) == set()


def test_shortened_names_count_as_mentions():
    name = "Austin v. Michigan Chamber of Commerce"
    assert is_mentioned(name, "Under *Austin v. Michigan* this is so")
    assert is_mentioned("United States v. Halper", "In U.S. v. Halper the Court")
    assert is_mentioned("United States v. Halper", "In United States v. Halper the Court")
    assert not is_mentioned(name, "Austin is a city. Michigan is a state.")


def test_seen_groups_always_go_to_development_and_groups_stay_whole():
    rows = [
        (
            listed(f"Over{i} v. Ruling", f"{200 + i} U.S. 1", 1950),
            [
                listed(f"Old{i} v. Case", f"{i} U.S. 7", 1850 + i),
                listed(f"Older{i} v. Case", f"{i} U.S. 9", 1850 + i),
            ],
        )
        for i in range(1, 41)
    ]
    found = build_entries([Row(a, tuple(b)) for a, b in rows], Finder([]), CUTOFF)
    divided = divide(found, {"g-3-7", "g-9-7"}, dev_groups=10, seed=1)
    parts = {}
    for entry in divided:
        parts.setdefault(entry.group, set()).add(entry.part)
    assert all(len(p) == 1 for p in parts.values())
    dev = {g for g, p in parts.items() if p == {"dev"}}
    assert {"g-3-7", "g-9-7"} <= dev and len(dev) == 10
    assert divide(found, {"g-3-7", "g-9-7"}, dev_groups=10, seed=1) == divided
