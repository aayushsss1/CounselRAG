import pytest

from counselrag.ingest.text import choose_opinions, clean


def split(text: str, **kwargs):
    source = [{"type": "010combined", "opinion_text": text}]
    return [(o.type, o.author, o.text) for o in choose_opinions(source, **kwargs)]


def kinds(text: str, **kwargs):
    return [(kind, author) for kind, author, _ in split(text, **kwargs)]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("we over-\n   rule it", "we overrule it"),
        ("the *275 court *428A held", "the court held"),
        ("the end. *1409But then", "the end. But then"),
        ("a foot\xad\nnote", "a footnote"),
        ("see note * below", "see note * below"),
        ("1980-\n1985", "1980-\n1985"),
        ("one\r\n\r\n\r\n\r\ntwo", "one\n\ntwo"),
    ],
)
def test_clean(raw, expected):
    assert clean(raw) == expected


OLD = """410 U.S. 1 (1973)
DOE v. ROE.
Mr. Smith argued the cause for petitioner, citing Lawyer v. Argument.
*5 MR. JUSTICE WHITE delivered the opinion of the Court.
We hold for the petitioner.[1]
Reversed.
MR. JUSTICE STEWART, concurring.
I agree.
*9A MR. JUSTICE DOUGLAS, with whom MR. JUSTICE BRENNAN joins, dissenting.
I would overrule Smith.[1]
NOTES
[1] The Court's note.
[2] Another.
[1] The dissent's note.
"""


def test_divides_an_older_text_and_drops_the_lawyers_arguments():
    parts = split(OLD, dissent_votes=2)
    assert [(k, a) for k, a, _ in parts] == [
        ("majority", ""),
        ("concurrence", "Stewart"),
        ("dissent", "Douglas"),
    ]
    assert "Lawyer v. Argument" not in " ".join(t for _, _, t in parts)
    assert "overrule Smith" in parts[2][2]


def test_footnotes_go_back_to_the_opinion_they_belong_to():
    court, concurrence, dissent = (t for _, _, t in split(OLD, dissent_votes=2))
    assert "The Court's note." in court and "Another." in court
    assert "note." not in concurrence
    assert "The dissent's note." in dissent and "The Court's note." not in dissent


def test_footnotes_with_an_unclear_owner_are_not_guessed():
    text = OLD.replace("overrule Smith.[1]", "overrule Smith.")
    assert kinds(text, dissent_votes=2)[-1] == ("unknown", "Footnotes")


def test_mentioning_a_dissent_does_not_start_one():
    text = (
        "JUSTICE WHITE delivered the opinion of the Court.\n"
        "Justice Stevens, dissenting in an earlier case, argued that this rule would never\n"
        "work in practice.\nWe disagree.\n"
    )
    assert kinds(text, dissent_votes=0) == [("majority", "")]


def test_a_hidden_dissent_is_not_credited_to_the_court():
    text = "JUSTICE WHITE delivered the opinion of the Court.\nAffirmed.\nI cannot agree.\n"
    assert kinds(text, dissent_votes=3) == [("combined_unsplit", "")]
    assert kinds(text, dissent_votes=0) == [("majority", "")]


@pytest.mark.parametrize(
    "note",
    [
        "MR. JUSTICE PECKHAM dissents.",
        "Mr. Justice BALDWIN dissented.",
        "Dissenting: MR. JUSTICE McKENNA.",
        "MR. JUSTICE BLACK and MR. JUSTICE DOUGLAS dissent.",
        "[For dissenting opinion of JUSTICE BRENNAN, see ante, p. 928.]",
    ],
)
def test_a_dissent_without_an_opinion_leaves_the_court_text_alone(note):
    text = f"JUSTICE WHITE delivered the opinion of the Court.\nAffirmed.\n{note}\n"
    assert kinds(text, dissent_votes=1) == [("majority", "")]


def test_a_dissent_note_followed_by_a_long_text_is_not_trusted():
    text = (
        "JUSTICE WHITE delivered the opinion of the Court.\nAffirmed.\n"
        "MR. JUSTICE PECKHAM dissents.\n" + "I cannot agree with any of this. " * 60
    )
    assert kinds(text, dissent_votes=1) == [("combined_unsplit", "")]


def test_one_text_labelled_as_the_lead_can_still_hold_several_opinions():
    source = [
        {
            "type": "020lead",
            "author_str": "Sotomayor",
            "opinion_text": "Justice SOTOMAYOR, concurring as to all but Part IV-A.\nI agree.\n"
            "Justice ALITO, with whom Justice KAGAN joins, dissenting.\nI do not.\n",
        }
    ]
    found = [(o.type, o.author) for o in choose_opinions(source, dissent_votes=3)]
    assert found == [("concurrence", "Sotomayor"), ("dissent", "Alito")]


def test_a_lead_that_is_only_the_courts_opinion_keeps_its_author():
    source = [{"type": "020lead", "author_str": "White", "opinion_text": "We affirm."}]
    assert [(o.type, o.author) for o in choose_opinions(source, 0)] == [("majority", "White")]


def test_nothing_is_cut_from_the_start_of_a_labelled_lead():
    text = (
        "Part I is mine.\nTHE CHIEF JUSTICE delivered the opinion of the Court as to Part II.\nII."
    )
    source = [{"type": "020lead", "author_str": "Kennedy", "opinion_text": text}]
    assert "Part I is mine." in choose_opinions(source, 0)[0].text


def test_plurality_comes_from_the_database():
    text = "JUSTICE WHITE announced the judgment of the Court.\nAffirmed.\n"
    assert kinds(text, dissent_votes=0, plurality=True) == [("plurality", "")]


def page(header: str, body: str, title: str = "2               DOE v. ROE") -> str:
    return f"{title}\n\n                    {header}\n\n{body}\n"


SLIP = "\f".join(
    [
        page(
            "Syllabus", "A summary citing Summary v. Only.", "(Slip Opinion)   OCTOBER TERM, 2012"
        ),
        page("Opinion of the Court", "JUSTICE KAGAN delivered the opinion of the Court."),
        "3               Cite as: 569 U. S. ____ (2013)\n\nA page with no header.\n",
        page("Opinion of KAGAN, J.", "A part without a majority."),
        page("Opinion of BREYER, J.", "JUSTICE BREYER, with whom X joins, concurring in part."),
        page("ALITO, J., dissenting", "I would affirm."),
        page("ALITO, J., dissenting", "More dissent."),
        page("THOMAS, J., concurring in part and dissenting in part", "Both."),
    ]
)


def test_slip_opinion_pages_say_who_is_speaking():
    parts = split(SLIP, dissent_votes=2)
    assert [(k, a) for k, a, _ in parts] == [
        ("majority", ""),
        ("plurality", "Kagan"),
        ("concurrence", "Breyer"),
        ("dissent", "Alito"),
        ("concur_dissent", "Thomas"),
    ]
    everything = " ".join(t for _, _, t in parts)
    assert "Summary v. Only" not in everything
    assert "Cite as" not in everything and "DOE v. ROE" not in everything
    assert "A page with no header." in parts[0][2]
    assert "I would affirm." in parts[3][2] and "More dissent." in parts[3][2]


def test_slip_pages_are_preferred_to_wrong_labels():
    source = [
        {"type": "020lead", "author_str": "Kagan", "opinion_text": "The Court. I would affirm."},
        {"type": "010combined", "opinion_text": SLIP},
    ]
    court = next(o for o in choose_opinions(source, dissent_votes=2) if o.type == "majority")
    assert "I would affirm." not in court.text


def test_separate_opinions_are_not_counted_twice():
    source = [
        {"type": "010combined", "opinion_text": "Everything together."},
        {"type": "020lead", "author_str": "White", "opinion_text": "The Court."},
        {"type": "040dissent", "author_str": "Douglas", "opinion_text": "Dissent."},
    ]
    found = [(o.type, o.text) for o in choose_opinions(source, dissent_votes=2)]
    assert found == [("majority", "The Court."), ("dissent", "Dissent.")]


def test_nothing_usable_gives_nothing():
    assert choose_opinions([{"type": "020lead", "opinion_text": "  "}]) == []
