"""Answer an overruling question with no language model: find the case and read its records.

This shows what a language model adds, so it must not be weak by accident. It knows how the
questions are worded, and uses the name, the citation and the year that they give. It is still a
fixed rule: it takes the first record as it stands.
"""

import re
from datetime import date, datetime

from ..graph.names import CITED
from ..graph.tools import GraphTools
from ..ingest.sources import CUTOFF
from ..retrieve.search import Search

_AS_OF = re.compile(r"As of (\w+ \d{1,2}, \d{4}): ")
# "Has the Court overruled X (1900)?" and "Y (1950), overruled X (1900). Is that correct?"
_NAMED = re.compile(r"\boverruled (.+?\(\d{4}\))")
_DESCRIBED = re.compile(r'a decision of (\d{4}) that a judge summed up as "(.+)"')


def lookup(question: str, graph: GraphTools, search: Search) -> dict:
    described, named = _DESCRIBED.search(question), _NAMED.search(question)
    if not (described or named):
        raise ValueError("The lookup answers only questions about overruling.")
    as_of = datetime.strptime(_AS_OF.match(question)[1], "%B %d, %Y").date()
    unknown = _answer("cannot_determine")
    if as_of.isoformat() > CUTOFF:
        return unknown
    if described:
        case_ids = graph.decided_in(int(described[1]))
        found = [x.case_id for x in search.search_passages(described[2], case_ids)]
    else:
        [answer] = graph.find_case(named[1])
        # One party in common, or a similar name, is not the case that was asked about.
        found = [
            x.case_id
            for x in answer.candidates
            if x.found_by in (*CITED, "name", "name, parties swapped")
        ]
    if not found:
        return unknown
    [records] = graph.overruling_records(found[0], as_of)
    if not records.results:
        return _answer("no_overruling_found")
    first = records.results[0]
    status = "overruled_in_part" if first.scope == "part" else "overruled"
    year = date.fromisoformat(first.decided).year if first.decided else None
    return _answer(status, first.name, first.citation, year)


def _answer(status: str, by: str | None = None, cite: str | None = None, year=None) -> dict:
    return {
        "explanation": "", "status": status, "overruled_by": by, "overruled_by_citation": cite,
        "year": year, "citations": [cite] if cite else [],
    }  # fmt: skip
