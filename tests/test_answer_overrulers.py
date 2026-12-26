import pytest

from counselrag.evals.key import Overruled
from counselrag.evals.overrulers import add, credited, same_case
from counselrag.evals.reading import Opinion, excerpts


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Alpha v. Beta, 800 U.S. 1 (1900), overruled, Gamma v. Delta, 850 U.S. 1.",
            {"850 U.S. 1"},
        ),
        ("Alpha, 800 U. S. 1, was overruled by Gamma, 850 U. S. 1.", {"850 U.S. 1"}),
        ("Alpha, 800 U.S. 1; we overruled, in Gamma, 850 U.S. 1, another case.", set()),
        ("Alpha, 800 U.S. 1, and Gamma, 850 U.S. 1, was overruled by Eta, 860 U.S. 1.", set()),
    ],
)
def test_who_later_opinions_credit(text, expected):
    assert credited([Opinion("x", "majority", text)], "800 U.S. 1") == expected


def test_a_readers_note_is_matched_to_a_decision_by_both_parties():
    assert same_case("Gamma v. Delta (1950)", "Gamma Corp. v. Delta")
    assert not same_case("Gamma v. Eta", "Gamma Corp. v. Delta")
    assert not same_case("", "Gamma Corp. v. Delta")


def test_an_added_decision_joins_groups_and_keeps_them_in_one_part():
    def entry(n, by, part):
        return Overruled(f"old{n}", f"{800 + n} U.S. 1", f"Old{n}", 1900 + n, (by,), (by,), (1960,),
                         False, f"g{n}", part)  # fmt: skip

    entries = [entry(1, "late", "test"), entry(2, "early", "dev"), entry(3, "other", "test")]
    correction = {"case_id": "old1", "by": "early", "name": "Early v. Case", "year": 1950}
    one, two, three = add(entries, [correction])
    assert one.by == ("early", "late") and one.by_years == (1950, 1960)
    assert one.group == two.group != three.group
    assert (one.part, two.part, three.part) == ("dev", "dev", "test")


def test_a_later_mention_by_name_alone_is_shown():
    text = (
        "The doctrine of Alpha v. Beta, 800 U.S. 1, was pressed on us. " + "Filler text. " * 200
        + "Any language in Alpha v. Beta contrary to this finding is rejected."
    )  # fmt: skip
    found = excerpts([Opinion("x", "majority", text)], "800 U.S. 1", "Alpha v. Beta", 5, mentions=3)
    assert any("is rejected" in x.text and x.telling for x in found)
