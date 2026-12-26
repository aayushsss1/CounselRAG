import time

import pytest

from counselrag.graph.grammar import HERE, claims, open_questions, sentences
from counselrag.graph.mentions import Cited, mentions, with_tokens


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("We therefore overrule §1§ and §2§.", [(1, HERE), (2, HERE)]),
        ("§1§, overruled by §2§.", [(1, 2)]),
        ("§2§, overruling §1§, settled this.", [(1, 2)]),
        ("In §2§ we overruled §1§.", [(1, 2)]),
        ("§1§ was overruled in §2§.", [(1, 2)]),
        ("§1§, overruled on other grounds, §2§.", [(1, 2)]),
        ("§1§ (overruling §2§).", [(2, 1)]),
        ("§1§, §2§, and §3§ are overruled.", [(1, HERE), (2, HERE), (3, HERE)]),
        ("See §1§; §2§, overruled in part by §3§.", [(2, 3)]),
        ("§1§ is hereby overruled, and the judgment in §2§ is affirmed.", [(1, HERE)]),
        ("§1§ is overruled; §2§ is reaffirmed.", [(1, HERE)]),
        ("See §3§, overruling in part §1§; §2§.", [(1, 3)]),
        ("See §3§, overruling §1§; §2§; §4§, and so on.", [(1, 3)]),
        ("§3§, overruling §1§, and §2§; §4§; §5§.", [(1, 3), (2, 3)]),
        ("See §3§, overruling §1§; §2§; and §4§.", [(1, 3)]),
        ("We overrule §1§, see also §2§.", [(1, HERE)]),
        ("§1§ was questioned in §2§, and overruled in §3§.", [(1, 3)]),
        ("§1§, reaffirmed in §2§, was overruled in §3§.", [(1, 3)]),
        ("We overrule §1§, and §2§ controls this case.", [(1, HERE)]),
        ("We overrule §1§ and §2§ to the extent that they differ.", [(1, HERE), (2, HERE)]),
        ("§1§ is overruled for the reasons given in §2§.", [(1, HERE)]),
        ("We overrule §1§; §2§; and §3§.", [(1, HERE), (2, HERE), (3, HERE)]),
        ("We overrule §1§, and §2§ is reaffirmed.", [(1, HERE)]),
        ("Unlike §1§, §2§ was overruled by §3§.", [(2, 3)]),
        ("§1§, which overruled §2§, was itself overruled by §3§.", [(2, 1), (1, 3)]),
        ("§1§ was overruled (as §2§ recognized) by §3§.", [(1, 3)]),
        ("§1§, which we now overrule, was wrong.", [(1, HERE)]),
        ("Because it cannot be squared with §2§, §1§ is overruled.", [(1, HERE)]),
        ("See §3§ (quoting §4§).9 We later overruled §1§ in §2§.", [(1, 2)]),
        ("The line of cases ended in the overruling of §1§ in §2§.", [(1, 2)]),
        ("The decision in §1§ must be regarded as overruled.", [(1, HERE)]),
        ("We hold that it does not, and overrule our decision in §1§.", [(1, HERE)]),
    ],
)
def test_who_overruled_whom(text, found):
    assert [(c.overruled, c.by) for c in claims(text, court=True)] == found


@pytest.mark.parametrize(
    "text",
    [
        "We decline to overrule §1§.",
        "They think that §1§ should be overruled.",
        "§2§, far from overruling §1§, reaffirmed it.",
        "Unless §1§ is overruled, the judgment stands.",
        "The clause was intended to overrule §1§.",
        "The demurrer was overruled. See §1§.",
        "The demurrer of Clark N. §1§ was overruled, and he answered.",
        "§1§ has long been overruled.",  # true, but it does not say by whom
        "The overruling of §1§ does not leave the States powerless.",
        "§2§ purported to overrule §1§.",
        "Although petitioner contends, with force, that §1§ was overruled by §2§, we disagree.",
        "The Court of Appeals held, erroneously, that §1§ was overruled by §2§.",
        "Precedents such as §1§, which we overrule only for the strongest reasons, bind us.",
        "§1§ was overruled, as we noted in §2§, by a later case.",
        "The Government seeks to overrule §1§.",
        "Nothing in §2§ overruled §1§.",
        "We doubt that §2§ overruled §1§.",
        "Overruling §1§ would not solve this problem.",
        "This first sentence overrules §1§ and prevents recovery.",
        "In other words, § 1367(a) unambiguously overrules §1§.",
        "It concluded that §1§ had implicitly been overruled by our decision in §2§.",
        "The overruling of §1§ would not solve this problem.",
        "They ask for the overruling of §1§.",
        "Are we to assume that §2§ has overruled §1§?",
        "We distinguish, rather than overrule, §1§.",
    ],
)
def test_questions_wishes_and_refusals_are_not_statements(text):
    assert claims(text, court=True) == []


def test_a_dissent_cannot_overrule():
    assert claims("I would overrule §1§.", court=False) == []
    assert claims("Today the Court in effect overrules §1§.", court=False) == []
    assert len(claims("§1§, overruled by §2§.", court=False)) == 1


def test_scope():
    (part,) = claims("§1§ is overruled to the extent that it holds otherwise.", court=True)
    (whole,) = claims("§1§ is overruled.", court=True)
    assert part.part and not whole.part


def test_a_statement_that_points_back_becomes_a_question():
    text = "The §1§ case followed §2§. Both cases are wrong, and they are now overruled. We affirm."
    assert claims(text, court=True) == []
    assert [x.numbers for x in open_questions(text, court=True)] == [(1, 2)]
    assert open_questions("§1§ is good law. The motion was not overruled.", court=True) == []


def test_tokens_swallow_pages_years_and_notes():
    text = (
        "See Alpha v. Beta, 700 U. S. 1, 5-7 (1950) (the rule is old), overruled by Gamma, supra."
    )
    start = text.index("Alpha"), text.index("Gamma")
    tokens = with_tokens(
        text, [(start[0], text.index(", 5-7"), "a"), (start[1], len(text) - 1, "c")]
    )
    assert tokens.text == "See §0§, overruled by §1§."
    assert tokens.cases == ["a", "c"]
    assert [(c.overruled, c.by) for c in claims(tokens.text, court=True)] == [(0, 1)]


def test_every_statement_can_be_found_again_in_the_stored_text():
    text = "We begin.  The rule of\nAlpha v.  Beta, 700 U. S. 1 (1950), is\noverruled. We affirm."
    start = text.index("Alpha")
    tokens = with_tokens(text, [(start, text.index(" (1950)"), "a")])
    (claim,) = claims(tokens.text, court=True)
    first, last = tokens.span(claim.start, claim.end)
    assert text[first:last] == text[text.index("The rule") : text.index(" We affirm")]
    token = tokens.text.index("§")
    assert text[slice(*tokens.span(token, token + 3))] == "Alpha v.  Beta, 700 U. S. 1 (1950)"
    assert [tokens.text[a:b] for a, b in sentences(tokens.text)][0] == "We begin."


def test_they_can_be_people_or_decisions():
    decisions = "See §1§ and §2§. They should be, and they now are, overruled."
    people = "See §1§ and §2§. They argue that both cases were overruled."
    assert [x.numbers for x in open_questions(decisions, court=True)] == [(1, 2)]
    assert open_questions(people, court=True) == []
    assert [(c.overruled, c.by) for c in claims("§1§ must be, and it is, overruled.", True)] == [
        (1, HERE)
    ]


def test_no_longer_good_law_is_a_question_too():
    text = "Cases like §1§ and §2§ are no longer good law under the Commerce Clause."
    assert [x.numbers for x in open_questions(text, court=True)] == [(1, 2)]
    assert open_questions("The plaintiff no longer lives there. See §1§.", court=True) == []


def test_supra_can_end_a_sentence():
    text = "We doubt Alpha v. Beta, supra. The views in it must be regarded as overruled."
    cited = [Cited(text.index("supra"), text.index("supra") + 6, "a", "Alpha v. Beta")]
    tokens = with_tokens(text, mentions(text, cited, {"a": "ALPHA v. BETA"}))
    assert tokens.text.startswith("We doubt §0§. The views")
    assert [x.numbers for x in open_questions(tokens.text, court=True)] == [(0,)]


@pytest.mark.parametrize(
    ("sentence", "by"),
    [
        ("They are now definitely overruled.", HERE),
        ("It must be regarded as overruled by the decision in this case.", HERE),
        ("We feel constrained definitely to overrule it.", HERE),
        ("These cases are no longer good law.", HERE),
        ("That part was overruled four years later in §9§.", 9),
        ("It was a holding since overruled by §9§.", 9),
        ("§9§ expressly overruled that decision.", 9),
        ("Although overruled in Alpha, C., & D. R. Co. v. §9§, that case came back.", 9),
        ("They were wrong, and accordingly should no longer be followed.", HERE),
        ("We cannot reconcile it with later cases, and we overrule it.", HERE),
        ("We think that they were wrong and should be, and now are, overruled.", HERE),
        ("That view (later substantially overruled, see Beta §9§) is old.", 9),
        ("That view should be deemed no longer controlling on this issue.", HERE),
        ("We can no longer adhere to that doctrine, whatever a legislature intends.", HERE),
        ("We therefore overrule so much of that opinion as says otherwise.", HERE),
    ],
)
def test_who_did_it_when_the_sentence_only_points_back(sentence, by):
    found = open_questions(f"We come to §1§. {sentence} The rest follows.", court=True)
    assert [(x.numbers, x.by) for x in found] == [((1,), by)]


@pytest.mark.parametrize(
    "sentence",
    [
        # true, but it does not say which decision overruled it
        "The Court has now overruled that decision.",
        "That holding was overruled a year later.",
        "In overruling them, the Court pointed to history.",
        # not about a precedent
        "The trial court overruled his challenge to the jury.",
        "The demurrer was overruled.",
        "He objected to the ruling, but the objections are those of §9§, and they are overruled.",
        "They were thought to be marked for the list of overruled cases.",
        "The lower court held that it was no longer good law.",
        "It will be overruled one day.",
        "The offer, we think, was correctly overruled.",
        "We adhere to this practice even when we overrule a case.",
        "It was objected that the deed was void; it was overruled.",
        "The Solicitor of the Department overruled the three earlier opinions.",
        "This case was overruled by the House of Lords three months before.",
        "The Supreme Court of Texas has since overruled that decision.",
        "Jury practice itself no longer follows the strictures of the common law.",
        "It is insisted that this decision is no longer controlling.",
        "Their effort to overrule its previous reading of state law failed.",
        "It fails, unless the decision has been overruled, and is no longer controlling.",
        "It is asserted that §9§ has in effect overruled the former case.",
        "Such minor differences provide no basis for our overruling it.",
        "They submit that it was wrong; that it is old; and that its reasons are no longer valid.",
        "No previous decision needed to be overruled.",
        "They submit that Pub. L. 96, 94 Stat. 79, says so, and that it is no longer valid.",
        'The court said: "We regard it as no longer controlling." That was right.',
        "The case in 6 Humphreys is overruled by that in 3 Swan 9.",
        "The same objections were made to the other treaty, and they must be overruled.",
    ],
)
def test_sentences_that_state_no_overruling(sentence):
    assert open_questions(f"We come to §1§. {sentence} The rest follows.", court=True) == []


def test_in_overruling():
    (claim,) = claims("§2§, in overruling §1§, did not go further.", court=True)
    assert (claim.overruled, claim.by) == (1, 2)


def test_a_quotation_is_the_word_of_somebody_else():
    text = "The Court observed that §1§ “must be regarded as overruled.” We agree."
    assert not claims(text, court=True)
    text = "We come to §1§. The Court said that it “must be regarded as overruled.” We agree."
    assert not open_questions(text, court=True)


def test_a_holding_can_be_what_is_overruled():
    (claim,) = claims("§1§’s holding in this respect must be overruled.", court=True)
    assert (claim.overruled, claim.by) == (1, HERE)
    assert claims("The two cases that §2§ overruled relied on this.", court=True) == []


def test_a_warning_word_is_not_part_of_a_name():
    text = "See Alpha v. Beta, 700 U. S. 1. Unless Alpha v. Beta is to be overruled, we stop."
    start = text.index("700")
    tokens = with_tokens(
        text,
        mentions(text, [Cited(start, start + 11, "a", "Alpha v. Beta")], {"a": "ALPHA v. BETA"}),
    )
    assert tokens.text.endswith("Unless §1§ is to be overruled, we stop.")
    assert claims(tokens.text, court=True) == []


def test_what_it_means_may_be_an_objection():
    ruling = "§1§ was cited. A demurrer was filed to the complaint. It was overruled."
    assert not open_questions(ruling, court=True)
    ruling = "§1§ was cited. We see no merit in the exceptions. They are overruled."
    assert not open_questions(ruling, court=True)
    decision = "The plea relied on §1§, a decision that was wrong. It is overruled."
    assert open_questions(decision, court=True)


def test_earlier_decisions_of_this_court_in():
    text = "§3§, which overruled earlier decisions of this Court in §1§, and §2§, came later."
    assert [(c.overruled, c.by) for c in claims(text, court=True)] == [(1, 3), (2, 3)]


@pytest.mark.parametrize(
    ("sentence", "found"),
    [
        ("I agree with the Court's decision to overrule §1§.", [1]),
        ("Therefore, I join the Court in its partial overruling of §1§ and §2§.", [1, 2]),
        # what a dissent calls an overruling is often none
        ("Today, the Court overrules §1§ and pretends to follow it.", []),
        ("I agree with the Court’s judgment, but I think it overrules §1§.", []),
        ("I do not agree with the Court that we should overrule §1§.", []),
        ("I am unable to agree with the Court’s decision to overrule §1§.", []),
        ("The Court has overruled §1§.", []),
        ("I would overrule §1§.", []),
    ],
)
def test_what_a_separate_opinion_says_the_court_does(sentence, found):
    assert [x.overruled for x in claims(sentence, court=False)] == found
    assert all(x.by == HERE for x in claims(sentence, court=False))


@pytest.mark.parametrize(
    "text",
    [
        "§1§" + " ," * 60 + " we overrule it",
        "overruled" + " in part" * 60,
        "a, " * 3000 + "overruled",
    ],
)
def test_odd_text_is_not_slow(text):
    start = time.perf_counter()
    claims(text, court=True)
    open_questions(text, court=True)
    assert time.perf_counter() - start < 1


def test_to_that_extent_is_in_part():
    (claim,) = claims("The Court holds that §2§ to that extent overruled §1§.", court=True)
    assert (claim.overruled, claim.by, claim.part) == (1, 2, True)
