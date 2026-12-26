"""Find every place where an opinion names a decision it cites, and turn each into a token.

Links give the citations. Opinions also write bare names, such as "we overrule Adkins". Once every
decision is a token such as §3§, the dots and commas of a citation cannot break a sentence.
"""

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from ..ingest.match import _words

# Parts of party names that opinions also use as ordinary words.
_NOT_A_NAME = frozenset(
    "COURT CONGRESS FIRST SECOND THIRD FOURTH FIFTH SIXTH SEVENTH EIGHTH NINTH TENTH AMENDMENT ACT"
    " CONSTITUTION CONSTITUTIONAL DISTRICT CIRCUIT JUSTICE CHIEF COMMERCE TAX INDIAN SOUTHERN"
    " NORTHERN EASTERN WESTERN PACIFIC ATLANTIC NATIONAL LABOR TRADE STATES CITIES GOVERNMENT"
    " GENERAL BASIC PEOPLE PUBLIC SOCIAL SECURITY EDUCATION FREEDOM PRESIDENT".split()
)
# Words that start a sentence or a clause, and are not the start of a name.
_NOT_IN_A_NAME = "|".join(
    (
        "In See The But And Cf Both Under Since Overruling Overruled As To If When Although "
        "Unless Until That While Before After Thus Nor Not No For We Our Because With "
        "Without Where Whether Of On At By From Neither Only However Moreover Indeed Even "
        "Once Here Today Also Then There Yet So Or Compare Accord Following Overrule Should "
        "Would Must Did Does Is Was Were Are Has Have Had Unlike Like Despite Between Among "
        "Through During Contrary Again Later Now Nothing Insofar Therefore Nevertheless "
        "Nonetheless Subsequently Recently Citing Quoting Applying Distinguishing "
        "Reaffirming Rejecting Relying Reconsidering What Who Why How"
    ).split()
)
# "Ry." and "Assn." belong to a name. "Government." and "Court." end the sentence before it.
_WORD = (
    rf"(?!(?:{_NOT_IN_A_NAME})\b)(?!(?:Court|Act|State|States|Clause|Rule|Case)\.)"
    r"(?:[A-Z][\w.'’&-]{0,5}\.|[A-Z](?:[\w.'’&-]*[\w'’&-])?)(?![\w.'’&-])"
)
_PARTY = re.compile(
    rf"\b({_WORD}(?:,?\s+(?:{_WORD}|of|the|&|ex|rel\.|et|al\.,?))*)\s+v(?:s)?\.?\s+$"
)
# What may follow a citation before the sentence goes on: pages, a year, a parallel citation.
_TAIL = re.compile(
    r"(?:\s*,?\s*(?:at\s+)?\d+(?:\s*[-–]\s*\d+)?(?:\s*,?\s*n\.\s*\d+)?(?=[\s,;:.)\]”]))*"
    r"(?:\s*[(\[][^()\[\]]{0,30}\d{4}[)\]])?"
)
_VERSUS = re.compile(r"\S+\s+v(?:s)?\.?\s+")
# "Chicago & North Western Ry. Co." is not the case that is called "Chicago" for short.
_LONGER = re.compile(r"\s*,?\s*&\s")
_NOTE = re.compile(r"\s*\([^()]{0,400}\)")


@dataclass(frozen=True)
class Cited:
    """One place where an opinion cites a decision."""

    start: int
    end: int
    case_id: str
    name: str = ""  # as the opinion writes it, just before the citation


@dataclass(frozen=True)
class Tokens:
    """The text of an opinion with a token in place of every decision, and with single spaces."""

    text: str
    cases: list[str]  # the case id behind each number
    origin: list[int]  # the position in the stored text of each character

    def span(self, first: int, last: int) -> tuple[int, int]:
        """Where a piece of this text is in the stored text."""
        return self.origin[first], self.origin[last - 1] + 1


def with_tokens(text: str, found: list[tuple[int, int, str]]) -> Tokens:
    found = sorted(found)
    starts = [x[0] for x in found]
    pieces: list[tuple[str, int, int]] = []  # words, first position, last position
    cases: list[str] = []
    last = 0
    for start, end, case_id in found:
        start = max(start, last)  # an overlap with the decision before
        if end <= last:
            continue
        after = bisect_left(starts, end)
        limit = starts[after] if after < len(starts) else len(text)
        # In "701 U. S. 1, 702 U. S. 2" the 702 is not a page of the first citation.
        end = _TAIL.match(text, end, limit).end()
        if text[start:end].count("(") > text[start:end].count(")") and text[end : end + 1] == ")":
            end += 1  # "Oldham v. Orr (9 Wall. 353)"
        while (note := _NOTE.match(text, end)) and not any(
            end <= x < note.end() for x in starts[bisect_left(starts, end) :][:1]
        ):
            end = note.end()  # "(the rule applies only to ...)" stands before "overruled by"
        gap = text[last:start]
        if cases and cases[-1] == case_id and gap.strip(" ,;\n") in ("", "v.", "vs.", "v"):
            last = end  # a parallel citation, or "Adkins" and "Children's Hospital"
            continue
        pieces += [(gap, last, start), (f"§{len(cases)}§", start, end)]
        cases.append(case_id)
        last = end
    pieces.append((text[last:], last, len(text)))
    letters, origin = [], []
    for piece, start, end in pieces:
        token = piece.startswith("§") and end - start != len(piece)
        for at, letter in enumerate(piece):
            if letter.isspace():
                if letters and letters[-1] != " ":
                    letters.append(" ")
                    origin.append(start + at)
                continue
            letters.append(letter)
            origin.append((end - 1 if at == len(piece) - 1 else start) if token else start + at)
    return Tokens("".join(letters), cases, origin)


def mentions(text: str, cited: list[Cited], names: dict[str, str]) -> list[tuple[int, int, str]]:
    """Every citation with its name, and every bare name of a cited decision, such as "Adkins"."""
    cited = sorted(cited, key=lambda x: x.start)
    starts = [x.start for x in cited]
    found = [(_with_name(text, x), _without_stop(text, x), x.case_id) for x in cited]
    owners = defaultdict(set)
    for case_id in {x.case_id for x in cited}:
        for word in party_words(names[case_id]):
            owners[word].add(case_id)
    single = {word: next(iter(cases)) for word, cases in owners.items() if len(cases) == 1}
    for m in re.finditer(r"\b[A-Z][A-Za-z'’]{2,}\b", text) if single else ():
        case_id = single.get(m[0].upper().replace("'", "").replace("’", ""))
        # The name in front of a citation is part of it, and so is a name inside one.
        near = cited[bisect_left(starts, m.start()) : bisect_right(starts, m.end() + 160)]
        if case_id and not (
            _LONGER.match(text, m.end()) or any(x.case_id == case_id for x in near)
        ):
            found.append((m.start(), m.end(), case_id))
    return [(_first_party(text, start), end, case_id) for start, end, case_id in found]


def party_words(name: str) -> set[str]:
    """The words, in capitals, by which an opinion may call a decision for short."""
    found: set[str] = set()
    for party in re.split(r"\sv(?:s|ersus)?\.?\s", name, flags=re.I)[:2]:
        # "DEMPSEY, KEEPER OF THE ARKANSAS STATE PENITENTIARY" is called Dempsey.
        found |= _words(party.split(",")[0])[0] - _NOT_A_NAME
    return found


def _without_stop(text: str, x: Cited) -> int:
    """ "Smith, supra." ends a sentence, so the full stop is not part of the citation."""
    return x.end - 1 if text[x.start : x.end].endswith(("supra.", "supra,", "supra;")) else x.end


def _first_party(text: str, start: int) -> int:
    """Move from "Pape" to the start of "Monroe v. Pape"."""
    if m := _PARTY.search(text, max(0, start - 150), start):
        return m.start(1)
    return start


def _with_name(text: str, x: Cited) -> int:
    """The start of the name in front of a citation, with all words of the first party."""
    first = x.name.split(" v. ")[0].split()[-1:] if " v. " in x.name else x.name.split()[:1]
    at = text.rfind(first[0], max(0, x.start - 200), x.start) if first else -1
    if at < 0:
        return x.start
    versus = _VERSUS.match(text, at)
    return min(at, _first_party(text, versus.end())) if versus else at
