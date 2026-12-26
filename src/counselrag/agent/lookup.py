"""Answer an overruling question with no language model: find the case and read its records.

This shows what a language model adds. It is a fixed rule, so it can be wrong in simple ways: it
takes the first record as it stands, and a case that is only described is whatever the search
finds first.
"""

import re
from datetime import datetime

from ..graph.tools import GraphTools
from ..ingest.sources import CUTOFF
from ..retrieve.search import Search

_AS_OF = re.compile(r"As of (\w+ \d{1,2}, \d{4}): ")
_CITE = re.compile(r"\d+ U\.S\. \d+")


def lookup(question: str, graph: GraphTools, search: Search) -> dict:
    as_of = datetime.strptime(_AS_OF.match(question)[1], "%B %d, %Y").date()
    unknown = _answer("cannot_determine")
    if as_of.isoformat() > CUTOFF:
        return unknown
    # "Y overruled X. Is that correct?" asks about X, which comes last.
    if cited := _CITE.findall(question):
        [found] = graph.find_case(cited[-1])
        case_ids = [x.case_id for x in found.candidates]
    else:
        case_ids = [x.case_id for x in search.search_passages(question[question.index(": ") + 2 :])]
    if not case_ids:
        return unknown
    [records] = graph.overruling_records(case_ids[0], as_of)
    if not records.results:
        return _answer("no_overruling_found")
    first = records.results[0]
    status = "overruled_in_part" if first.scope == "part" else "overruled"
    year = int(first.decided[:4]) if first.decided else None
    return _answer(status, first.name, first.citation, year)


def _answer(status: str, by: str | None = None, cite: str | None = None, year=None) -> dict:
    return {
        "explanation": "", "status": status, "overruled_by": by, "overruled_by_citation": cite,
        "year": year, "citations": [cite] if cite else [],
    }  # fmt: skip
