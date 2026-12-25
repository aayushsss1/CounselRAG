import pytest

from counselrag.ingest.text import choose_opinions, clean, decode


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
        ("a well-\nknown rule", "a well-known rule"),
        ("one *142 two *143 three *14415 U.S.C. 2", "one two three 15 U.S.C. 2"),
        ("*12 a 162-*13163 (1951)", "a 162-163 (1951)"),
        ("341 U. S. *4631956 and *464 on", "341 U. S. 1956 and on"),
        ("as *2 noted the attempt *310 to define", "as noted the attempt to define"),
        ("*76 a *77quitclaim deed *78 b", "a quitclaim deed b"),
        ("*1408 a *1409 b *140 c *141 d", "a b c d"),
        ("a stray *604573 number", "a stray *604573 number"),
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


def test_a_labelled_concurrence_can_hold_a_dissent():
    source = [
        {"type": "020lead", "author_str": "Alito", "opinion_text": "We reverse."},
        {
            "type": "030concurrence",
            "author_str": "Kavanaugh",
            "opinion_text": "Justice KAVANAUGH, concurring.\nI join.\n"
            "Justice GINSBURG, with whom Justice SOTOMAYOR joins, dissenting.\nI do not.\n",
        },
    ]
    found = [(o.type, o.author, "I do not." in o.text) for o in choose_opinions(source, 2)]
    assert found == [
        ("majority", "Alito", False),
        ("concurrence", "Kavanaugh", False),
        ("dissent", "Ginsburg", True),
    ]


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


def first_page(header: str, body: str) -> str:
    caption = "SUPREME COURT OF THE UNITED STATES\n_____\nNo. 1\nDOE v. ROE\n[June 1, 2013]\n"
    return page(header, caption + body, "                Cite as: 569 U. S. ____ (2013)          1")


SLIP = "\f".join(
    [
        page(
            "Syllabus", "A summary citing Summary v. Only.", "(Slip Opinion)   OCTOBER TERM, 2012"
        ),
        first_page(
            "Opinion of the Court",
            "  JUSTICE KAGAN delivered the opinion of the Court,\nexcept as to Part II.",
        ),
        "3               Cite as: 569 U. S. ____ (2013)\n\nA page with no header.\n",
        page("Opinion of KAGAN, J.", "A part without a majority."),
        first_page(
            "Opinion of BREYER, J.",
            "  JUSTICE BREYER, with whom X joins, con-\ncurring in part.",
        ),
        first_page("ALITO, J., dissenting", "  JUSTICE ALITO, dissenting.\nI would affirm."),
        page("ALITO, J., dissenting", "More dissent."),
        first_page(
            "Opinion of THOMAS, J.",
            "  JUSTICE THOMAS, concurring in part and dissenting in part.\nBoth.",
        ),
    ]
)


def test_slip_opinion_pages_say_who_is_speaking():
    parts = split(SLIP, dissent_votes=2)
    assert [(k, a) for k, a, _ in parts] == [
        ("majority", "Kagan"),
        ("plurality", "Kagan"),
        ("concurrence", "Breyer"),
        ("dissent", "Alito"),
        ("concur_dissent", "Thomas"),
    ]
    everything = " ".join(t for _, _, t in parts)
    assert "Summary v. Only" not in everything
    assert "Cite as" not in everything and "2 DOE v. ROE" not in everything
    assert "A page with no header." in parts[0][2]
    assert "I would affirm." in parts[3][2] and "More dissent." in parts[3][2]


# These headers are copied from real files, where two headers were printed on top of each other.
@pytest.mark.parametrize(
    ("garbled", "opening", "expected"),
    [
        (
            "TOpinion J.,Tconcurring\nHOMAS, J.",
            "JUSTICE THOMAS, with whom JUSTICE GORSUCH joins, concurring in part.",
            ("concurrence", "Thomas"),
        ),
        (
            "Opinion\nALITO, J.,ofdissenting\nthe Court",
            "JUSTICE ALITO, dissenting.",
            ("dissent", "Alito"),
        ),
        (
            "THOMAS\nTHOMAS , J., concurring\n, J., concurring in judgment",
            "JUSTICE THOMAS, concurring in the judgment.",
            ("concurrence", "Thomas"),
        ),
    ],
)
def test_an_unreadable_header_does_not_hide_a_new_opinion(garbled, opening, expected):
    text = "\f".join(
        [
            page("Syllabus", "Summary.", "(Slip Opinion)   OCTOBER TERM, 2012"),
            first_page("Opinion of the Court", "JUSTICE KAGAN delivered the opinion of the Court."),
            first_page(garbled, opening + "\nSeparate text."),
            page(garbled, "More separate text."),
        ]
    )
    court, separate = split(text, dissent_votes=0)
    assert court[:2] == ("majority", "Kagan") and "eparate text" not in court[2]
    assert separate[:2] == expected and "More separate text." in separate[2]


def test_a_lead_opinion_after_the_summary_survives_an_unreadable_header():
    garbled = "OpinionofofGthe\nOpinion Court\nORSUCH , J."
    text = "\f".join(
        [
            page("Syllabus", "Summary.", "(Slip Opinion)   OCTOBER TERM, 2018"),
            first_page(
                garbled,
                "JUSTICE GORSUCH announced the judgment of the Court and\ndelivered an opinion.",
            ),
            page(garbled, "The second page."),
        ]
    )
    [lead] = split(text, dissent_votes=0)
    assert lead[:2] == ("plurality", "Gorsuch")
    assert "announced the judgment" in lead[2] and "The second page." in lead[2]


def test_an_unreadable_header_inside_the_lead_marks_a_part_without_a_majority():
    text = "\f".join(
        [
            first_page(
                "Opinion of the Court", "JUSTICE KENNEDY delivered the opinion of the Court."
            ),
            page("OpinionofofKthe\nOpinion Court\nENNEDY , J.", "Only a plurality agreed."),
            page("Appendix A to opinionCourt Court\nOpinion of the of the", "A table."),
        ]
    )
    assert kinds(text, dissent_votes=0) == [("majority", "Kennedy"), ("plurality", "Kennedy")]


def test_justices_can_dissent_together():
    text = "\f".join(
        [
            first_page("Opinion of the Court", "JUSTICE KAGAN delivered the opinion of the Court."),
            first_page("SCALIA, THOMAS, and ALITO, JJ., dissenting", "JUSTICE SCALIA, dissenting."),
            page("SCALIA, THOMAS, and ALITO, JJ., dissenting", "Their second page."),
        ]
    )
    assert [kind for kind, _ in kinds(text, dissent_votes=3)] == ["majority", "dissent"]


COURT = "JUSTICE WHITE delivered the opinion of the Court.\nWe affirm.\n"


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        (
            "Justice Stevens,\nwith whom Justice Ginsburg joins, dissenting.",
            ("dissent", "Stevens"),
        ),
        (
            "Mr. Justice Harlan, with whom Mr. Justice Frankfurter\njoins, concurring.",
            ("concurrence", "Harlan"),
        ),
        (
            "Me. Justice Douglas, with whom Me. Justice Black concurs, dissenting.",
            ("dissent", "Douglas"),
        ),
        ("Mr Justice BALDWIN, dissenting.", ("dissent", "Baldwin")),
        (
            "Opinion of Mr. Justice Brennan, Mr. Justice White, and Mr. Justice Marshall, "
            "concurring in the judgment in part and dissenting in part.",
            ("concur_dissent", "Brennan"),
        ),
        (
            "Mr. Justice Black,\nwhom\nMr. Justice Douglas joins, dissenting.",
            ("dissent", "Black"),
        ),
        (
            "Justice White,\nwith whom\nThe Chief Justice,\nJustice Kennedy,\nand\n"
            "Justice Souter join,\nconcurring in part.",
            ("concurrence", "White"),
        ),
        ("MR. JUSTICE DOUGLAS.", ("unknown", "Douglas")),
        ("Separate opinion of Mr. Justice McReynolds.", ("unknown", "Mcreynolds")),
        ("Mr. Justice Marshall.", ("unknown", "Marshall")),
        ("Baldwin, Justice.", ("unknown", "Baldwin")),
        (
            "MR. JUSTICE BROWN, with whom concurred MR. JUSTICE GRAY, assenting to the judgment.",
            ("concurrence", "Brown"),
        ),
    ],
)
def test_every_real_form_of_heading_starts_a_new_opinion(heading, expected):
    parts = split(f"{COURT}{heading}\nMy own view.\n", dissent_votes=0)
    assert [(k, a) for k, a, _ in parts] == [("majority", ""), expected]
    assert "My own view." in parts[1][2] and "My own view." not in parts[0][2]


@pytest.mark.parametrize(
    "line",
    [
        "Opinion of Mr. Justice Reed, supra, p. 461.",
        "The rule was stated by\nMr. Justice Holmes.",
        "It is so.\nMr. Justice Butler\nand I are of opinion that it is so.",
        "Justice Stevens\nargued the point while he was still at the bar, concurring with others",
    ],
)
def test_mentioning_a_justice_does_not_start_an_opinion(line):
    assert kinds(f"{COURT}{line}\nWe go on.\n", dissent_votes=0) == [("majority", "")]


def test_the_courts_opening_may_also_say_concurring_in_part():
    text = (
        "Justice Souter announced the judgment of the Court and delivered the opinion of the Court "
        "with respect to Part I, concurring in part.\nThe Court's text.\n"
        "Justice Scalia delivered the opinion of the Court with respect to Part II, and a "
        "dissenting opinion.\nMixed text.\n"
    )
    source = [{"type": "020lead", "author_str": "Souter", "opinion_text": text}]
    found = [(o.type, o.author) for o in choose_opinions(source, dissent_votes=4)]
    assert found == [("majority", "Souter"), ("combined_unsplit", "Scalia")]


def test_a_dissent_printed_after_the_footnotes_is_found():
    text = f"{COURT}Noted.[1]\nNOTES\n[1] A note.\nJustice Stevens, dissenting.\nI would not.\n"
    court, dissent = split(text, dissent_votes=1)
    assert court[0] == "majority" and "A note." in court[2] and "I would not." not in court[2]
    assert dissent[:2] == ("dissent", "Stevens")


def test_opinions_are_only_dropped_when_another_entry_repeats_them():
    first = "Justice STEVENS, dissenting.\n" + "The statute says nothing of the kind here. " * 9
    second = "Justice STEVENS, dissenting.\n" + "A different argument about another rule. " * 9
    lead = {"type": "020lead", "author_str": "White", "opinion_text": f"We affirm.\n{first}"}
    other = {"type": "040dissent", "author_str": "Stevens", "opinion_text": first}
    assert [o.type for o in choose_opinions([lead, other], 1)] == ["majority", "dissent"]
    other["opinion_text"] = second
    found = choose_opinions([lead, other], 1)
    assert [o.type for o in found] == ["majority", "dissent", "dissent"]


def test_an_unnamed_opinion_counts_as_the_dissent_only_if_it_disagrees():
    heading = f"{COURT}Mr. Justice Marshall.\n"
    assert kinds(heading + "I cannot agree.\n", dissent_votes=1)[0] == ("majority", "")
    assert kinds(heading + "I add one point.\n", dissent_votes=1)[0] == ("combined_unsplit", "")


def test_when_every_justice_speaks_no_text_is_called_the_courts():
    text = (
        "CALDER v. BULL.\nError to Connecticut.\n"
        "Chase, Justice.\nI think so.\nCushing, Justice.\nSo do I.\n"
    )
    assert kinds(text, dissent_votes=0) == [
        ("unknown", ""),
        ("unknown", "Chase"),
        ("unknown", "Cushing"),
    ]


@pytest.mark.parametrize(
    "counsel", ["Mr. W. Hallett Phillips for appellant.", "Mr. Durant, contra."]
)
def test_a_lower_courts_judgment_is_not_the_end_of_the_case(counsel):
    text = (
        f"The court below dismissed the bill, and he appealed.\n{counsel}\nWOODS, J.\nWe agree.\n"
    )
    [(kind, _, body)] = split(text, dissent_votes=0)
    assert kind == "majority" and body.startswith("WOODS, J.")


def test_a_short_labelled_opinion_does_not_swallow_the_next_justices():
    source = [
        {
            "type": "020lead",
            "author_str": "Black",
            "opinion_text": "Mr. Justice Black\nWe reverse.",
        },
        {
            "type": "030concurrence",
            "author_str": "Stewart",
            "opinion_text": "Mr. Justice Stewart\nconcurs in the judgment in No. 544.\n"
            "Mr. Justice Douglas.\nOhio has closed its ballot to new parties.",
        },
    ]
    found = [(o.type, o.author, o.text) for o in choose_opinions(source, dissent_votes=0)]
    assert [f[:2] for f in found] == [
        ("majority", "Black"),
        ("concurrence", "Stewart"),
        ("unknown", "Douglas"),
    ]
    assert "Ohio" in found[2][2] and "Ohio" not in found[1][2]


def test_a_single_name_opens_the_courts_opinion():
    text = "EX PARTE BURFORD.\nHabeas corpus.\nMARSHALL, Ch. J.\nThe prisoner is discharged.\n"
    [(kind, _, body)] = split(text, dissent_votes=0)
    assert kind == "majority" and body.startswith("MARSHALL")


def test_a_name_alone_after_a_judgment_starts_a_separate_opinion():
    text = (
        "The rule is clear. " * 40 + "\nThe judgment is reversed.\nJOHNSON, J.\nI cannot agree.\n"
    )
    court, separate = split(text, dissent_votes=1)
    assert court[0] == "majority" and court[2].startswith("The rule is clear.")
    assert separate[:2] == ("unknown", "Johnson")


def test_a_name_alone_starts_the_courts_opinion_after_long_arguments():
    text = "Mr. Brent argued at length. " * 60 + "\nMr. Justice GRIER.\nWe affirm.\n"
    [(kind, _, body)] = split(text, dissent_votes=0)
    assert kind == "majority" and body.startswith("Mr. Justice GRIER.") and "Brent" not in body


def test_an_opening_sentence_can_be_on_the_second_page():
    text = "\f".join(
        [
            first_page("Opinion of the Court", "A VERY LONG LIST OF PARTIES"),
            page("Opinion of the Court", "JUSTICE SCALIA delivered the opinion of the Court."),
            page("Opinion of CALIA, J.", "Only a plurality agreed."),
        ]
    )
    assert kinds(text, dissent_votes=0) == [("majority", "Scalia"), ("plurality", "Scalia")]


def test_early_reports_drop_the_lawyers_arguments():
    text = (
        "Mr Rowan, for the plaintiff in error, contended that the act was void.\n"
        "Mr Justice STORY delivered the opinion of the Court.\n" + "We disagree. " * 20
    )
    [(kind, _, body)] = split(text, dissent_votes=0)
    assert kind == "majority" and "Rowan" not in body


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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Alpha &amp; Co.", "Alpha & Co."),
        ("&sect; 2, &#167; 3, &#xA7; 4", "§ 2, § 3, § 4"),
        ("the rule\x97and \u0e42\x80\x94 the C\x9cur", "the rule—and — the Cœur"),
        ("Note.\x86 See \x9e 2 &amp;emdash; now", "Note.† See § 2 — now"),
        ("wares, &c.; AT&T; R&D &copy 1999", "wares, &c.; AT&T; R&D &copy 1999"),
    ],
)
def test_web_codes_become_characters_and_real_ampersands_stay(raw, expected):
    assert decode(raw) == expected


def test_opinions_are_decoded():
    [opinion] = choose_opinions([{"type": "010combined", "opinion_text": "Alpha &amp; Co. lose."}])
    assert opinion.text == "Alpha & Co. lose."
