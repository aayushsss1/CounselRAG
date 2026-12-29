"""The tools a model may use in each condition, and the limit on what it may read.

Every condition with tools has the same limits and the same words about each tool. The conditions
differ only in which tools there are, and in whether passages carry notes about overrulings.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date

from ..graph.store import HIDDEN
from ..graph.tools import RESULTS, TYPES, GraphTools, compact
from ..retrieve.search import RESULTS as PASSAGES
from ..retrieve.search import Found, Search

CALLS = 6  # for one question
ROOM = 24_000  # characters to read for one question: 6,000 tokens of four characters

_SEARCH = ("find_case", "search_passages")
CONDITIONS = {
    "text": _SEARCH,
    "list": (*_SEARCH, "overruling_records"),
    "citations": (*_SEARCH, "citing_cases", "cited_cases"),
    "graph": (*_SEARCH, "overruling_records", "citing_cases", "cited_cases"),
}
_IDS = {
    "type": "array", "items": {"type": "string"},
    "description": "Ids of cases, as find_case and the other tools give them",
}  # fmt: skip
_TYPE = {"type": "string", "enum": list(TYPES), "description": "Only opinions of this type"}


# About four in ten known overrulings are missing in the records (docs/DESIGN.md).
_NO_RECORD = (
    "No record. The records are incomplete, so this does not show that the case still stands. "
    "Look for later opinions about it with the other tools."
)

_RECORDS = (
    "Each result with a name is a decision that overruled this case, as a program read it in the "
    "opinions. If no scope is given, they do not say whether all of the case was overruled."
)


def _day(what: str) -> dict:
    return {"type": "string", "description": f"{what}, written as 1954-05-17"}


# name: what it says to the model, its arguments, and those that it cannot do without
_TOOLS = {
    "find_case": (
        "Find decisions by name or citation. Gives up to five candidates for each, with their "
        "ids, citations and years.",
        {"names_or_citations": {"type": "array", "items": {"type": "string"}}},
        ["names_or_citations"],
    ),
    "search_passages": (
        f"Search the text of all opinions. Gives the {PASSAGES} best passages. A question in "
        "plain words, a case name or a citation all work.",
        {
            "query": {"type": "string"},
            "case_ids": _IDS | {"description": "Search only the opinions of these cases"},
            "before": _day("Only decisions made before this day"),
        },
        ["query"],
    ),
    "overruling_records": (
        "Which decisions overruled these cases, as far as the opinions in the collection say so. "
        "Gives the date, how much was overruled, and the passages that say it.",
        {"case_ids": _IDS, "as_of": _day("Only overrulings up to this day")},
        ["case_ids"],
    ),
    "citing_cases": (
        f"Which later decisions cite these cases, those that cite them most first. At most "
        f"{RESULTS} and the total.",
        {
            "case_ids": _IDS, "opinion_type": _TYPE,
            "after": _day("Only decisions made after this day"),
            "before": _day("Only decisions made before this day"),
        },
        ["case_ids"],
    ),
    "cited_cases": (
        f"Which decisions these cases cite, most cited first. At most {RESULTS} and the total.",
        {"case_ids": _IDS, "opinion_type": _TYPE},
        ["case_ids"],
    ),
}  # fmt: skip


def specs(condition: str) -> list[dict]:
    """What a model is told about the tools of a condition."""
    return [
        {
            "name": name,
            "description": words,
            "parameters": {"type": "object", "properties": arguments, "required": needed},
        }
        for name, (words, arguments, needed) in _TOOLS.items()
        if name in CONDITIONS.get(condition, ())
    ]


@dataclass
class Read:
    """What one question has used and seen so far."""

    calls: int = 0
    characters: int = 0
    case_ids: set[str] = field(default_factory=set)

    @property
    def done(self) -> bool:
        return self.calls >= CALLS or self.characters >= ROOM


class Toolbox:
    def __init__(self, condition: str, graph: GraphTools, search: Search):
        self._graph, self._search = graph, search
        self._names = CONDITIONS.get(condition, ())  # none if the search is made for the model
        self._noted = "overruling_records" in self._names
        if self._noted and not graph.has_overrulings:
            raise ValueError("This graph was built without overruling records.")
        self.specs = specs(condition)

    def call(self, name: str, arguments: dict, read: Read) -> str:
        """The answer to one call. A mistake by the model is explained to it, and counts."""
        if read.calls >= CALLS:
            return _error("No tool calls are left. Answer with what you have.")
        read.calls += 1
        if not name:
            return _error(
                "This call could not be read. Begin every call with the name of its tool."
            )
        if name not in self._names:
            return _error(f"There is no tool {name!r}. The tools are {', '.join(self._names)}.")
        try:
            checked = _checked(name, arguments)
        except ValueError as problem:
            return _error(str(problem))
        # From here on an error is one of the program, and must not pass for one of the model.
        return self._give(getattr(self, f"_{name}")(**checked), read)

    def passages(self, question: str, read: Read) -> str:
        """The best passages for a question, as many as may be read: retrieval in a single shot."""
        found = self._search.search_passages(question, most=ROOM // 500)
        return self._give([{"results": [self._passage(x) for x in found]}], read)

    def _find_case(self, names_or_citations: list[str]) -> list[dict]:
        return [asdict(x) for x in self._graph.find_case(names_or_citations)]

    def _search_passages(
        self, query: str, case_ids: list[str] | None = None, before: date | None = None
    ) -> list[dict]:
        found = self._search.search_passages(query, case_ids, before)
        notes = [] if found else ["No passage fits."]
        return [{"results": [self._passage(x) for x in found], "notes": notes}]

    def _overruling_records(self, case_ids: list[str], as_of: date | None = None) -> list[dict]:
        found = [asdict(x) for x in self._graph.overruling_records(case_ids, as_of)]
        for x in found:
            if x["name"] and not x["results"]:
                x["notes"] = [*x["notes"], _NO_RECORD]
            if any(y["case_id"] for y in x["results"]):
                x["notes"] = [_RECORDS, *x["notes"]]
            for record in x["results"]:
                record["evidence"] = [_shown(y) for y in record["evidence"]]
                record["scope"] = _scope(record["scope"])
        return found

    def _citing_cases(self, case_ids: list[str], **limits) -> list[dict]:
        return [asdict(x) for x in self._graph.citing_cases(case_ids, **limits)]

    def _cited_cases(self, case_ids: list[str], opinion_type: str | None = None) -> list[dict]:
        return [asdict(x) for x in self._graph.cited_cases(case_ids, opinion_type)]

    def _passage(self, x: Found) -> dict:
        return {
            "case_id": x.case_id, "name": x.case_name, "citation": x.citation,
            "decided": x.decided.isoformat(), "opinion_type": x.opinion_type,
            "notes": self._notes(x.case_id) if self._noted else [], "text": x.text,
        }  # fmt: skip

    def _notes(self, case_id: str) -> list[str]:
        """What the overruling records say about the decision that a passage is from. The date is
        always there, because the question may be about an earlier day."""
        [answer] = self._graph.overruling_records(case_id)
        return [
            f"Overruled{' in part' if x.scope == 'part' else ''} by {x.name}, {x.citation}, "
            f"on {x.decided}."
            for x in answer.results
            if x.case_id
        ]

    def _give(self, values: list[dict], read: Read) -> str:
        """The text for the model. Results are left out from the end until it may be read."""
        text, left_out = compact(values), 0
        while len(text) > ROOM - read.characters:
            longest = max(values, key=lambda x: len(_results(x)))
            if not _results(longest):
                return _error("This answer is longer than what you may still read. Answer now.")
            _results(longest).pop()
            left_out += 1
            note = f"{left_out} results left out, because you may read only so much."
            text = compact([*values, {"notes": [note]}])
        read.characters += len(text)
        read.case_ids |= set(re.findall(r'"case_id":"([^"]+)"', text))
        return text


def _scope(scope: str) -> str:
    """Models took "unclear" for a doubt about the overruling itself, so it is left out."""
    return "" if scope == "unclear" else scope


def _shown(evidence: dict) -> dict:
    """A passage without what only its reader at the desk needs. Some passages are blanked out
    until the test is registered. The words that stand there instead would mislead a model."""
    text = "" if evidence["text"] == HIDDEN else evidence["text"]
    kept = {k: v for k, v in evidence.items() if k != "confidence"}
    return kept | {"text": text, "scope": _scope(evidence["scope"])}


def _several(value) -> list[str]:
    """A list, one item without brackets, or a list written as text: '["a", "b"]'."""
    if isinstance(value, str) and value.lstrip().startswith("["):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    return [str(x) for x in (value if isinstance(value, list) else [value])]


def _results(value: dict) -> list:
    return value.get("results") or value.get("candidates") or []


def _error(text: str) -> str:
    return json.dumps({"error": text}, ensure_ascii=False)


def _checked(name: str, arguments: dict) -> dict:
    """The arguments that count, in the types that the tools expect. Empty ones are left out,
    because small models often fill in every argument that there is."""
    _, known, needed = _TOOLS[name]
    given = {k: v for k, v in arguments.items() if v not in (None, "", [], "[]", "null", "None")}
    if unknown := given.keys() - known.keys():
        raise ValueError(f"{name} has no argument {min(unknown)!r}, only {', '.join(known)}.")
    if missing := [x for x in needed if x not in given]:
        raise ValueError(f"{name} needs {missing[0]!r}.")
    checked: dict = {}
    for key, value in given.items():
        kind = known[key]
        if kind["type"] == "array":
            checked[key] = _several(value)
        elif "enum" in kind and value not in kind["enum"]:
            raise ValueError(f"{key} must be one of {', '.join(kind['enum'])}.")
        elif "written as" in kind.get("description", ""):
            try:
                checked[key] = date.fromisoformat(str(value))
            except ValueError:
                raise ValueError(f"{key} must be a day such as 1954-05-17.") from None
        else:
            checked[key] = str(value)
    return checked
