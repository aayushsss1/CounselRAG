import pytest

from counselrag.evals import build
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


def reading(answer, quote=""):
    return {"answer": answer, "passage": "A" if quote else "", "quote": quote, "by": ""}


def test_only_the_courts_own_words_confirm_a_decision(tmp_path):
    """Both readers must see it, and at least one quotation must come from the Court."""
    said = "that case is hereby overruled"
    items, answers = [], {"E": [], "F": []}
    cases = [  # who speaks, then the answers of both readers
        ("both", "majority", "overruled", "overruled"),
        ("dissent", "dissent", "overruled", "overruled"),
        ("split", "majority", "overruled", "not_overruled"),
        ("neither", "majority", "not_overruled", "not_overruled"),
    ]
    for n, (case_id, opinion, *found) in enumerate(cases, 1):
        shown = [
            {"later_id": "x", "later_case": "x", "opinion": opinion, "text": f"We say {said}."}
        ]
        items.append({"item": f"o{n:03d}", "case_id": case_id, "cite": "800 U.S. 1", "name": "Old",
                      "year": 1900, "by": "x", "by_name": "New", "by_year": 1950,
                      "excerpts": shown})  # fmt: skip
        for reader, answer in zip(answers, found, strict=True):
            answers[reader].append({"item": f"o{n:03d}", **reading(answer, said)})
    build._write(tmp_path / "others_items.jsonl", items)
    build._write(tmp_path / "others_unread.jsonl", [{"case_id": "silent", "by": "y"}])
    for reader, lines in answers.items():
        (tmp_path / "answers" / reader).mkdir(parents=True)
        build._write(tmp_path / "answers" / reader / "packet_01.jsonl", lines)
    build.correct(tmp_path)
    kept = build._records(tmp_path / "corrections.jsonl")
    unsure = build._records(tmp_path / "unsure_overrulers.jsonl")
    assert [row["case_id"] for row in kept] == ["both"]
    assert [row["case_id"] for row in unsure] == ["dissent", "silent", "split"]
