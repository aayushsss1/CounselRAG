import random

import pytest

from counselrag.retrieve.passages import LONGEST, SHORTEST, split

SENTENCE = "The Court has considered this question before and answers it in the same way today. "


def pieces(text):
    return [text[start:end] for start, end in split(text)]


def test_a_short_opinion_is_one_passage():
    assert pieces("  Affirmed.\n") == ["Affirmed."]
    assert pieces(" \n ") == []


def test_short_paragraphs_are_joined_and_cuts_follow_paragraphs():
    paragraph = (SENTENCE * 5).strip()
    text = "\n\n".join([paragraph] * 9)
    found = pieces(text)
    assert len(found) == 3
    assert all(len(p) % (len(paragraph) + 2) == len(paragraph) for p in found)


def test_a_long_paragraph_is_cut_between_sentences():
    found = pieces(SENTENCE * 60)
    assert len(found) > 2 and all(p.startswith("The") and p.endswith("today.") for p in found)


def test_printed_lines_are_not_paragraphs():
    """Slip opinions have a line break after every line, so most of them are inside a sentence."""
    words = (SENTENCE * 60).split()
    text = "\n".join(" ".join(words[n : n + 9]) for n in range(0, len(words), 9))
    assert all(p.endswith("today.") for p in pieces(text))


@pytest.mark.parametrize(
    "citation",
    ["Alpha v.\nBeta, 715 U. S.\n900", "Alpha Co. v. Beta, 17 Stat. 13", "Mr. Justice Gamma"],
)
def test_no_cut_inside_a_citation(citation):
    found = pieces(f"As {citation} Says, the rule is old and it stands today. " * 100)
    assert len(found) > 2 and all(p.startswith("As") and p.endswith("today.") for p in found)


def test_a_heading_stays_with_what_follows():
    text = SENTENCE * 15 + "\nII\n\n" + SENTENCE * 15
    assert [p[:2] for p in pieces(text)] == ["Th", "II"]


def test_every_text_is_covered_once_whatever_it_looks_like():
    rng = random.Random(1)
    bits = ["word", "Alpha v. Beta", ". ", ".\n", "\n\n", " ", "x" * 900, "715 U. S. 9", "? ", "”"]
    for _ in range(200):
        text = "".join(rng.choices(bits, k=rng.randint(1, 400)))
        found = split(text)
        assert "".join("".join(text[a:b] for a, b in found).split()) == "".join(text.split())
        assert all(a < b <= c for (a, b), (c, _) in zip(found, found[1:], strict=False))
        assert all(text[a:b] == text[a:b].strip() for a, b in found)
        assert all(b - a <= LONGEST for a, b in found)
        assert len(found) < 2 or min(b - a for a, b in found) >= SHORTEST - 100
