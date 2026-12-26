"""Decide which decision a citation means.

A volume and page are not enough. Many short decisions can start on one page, page numbers are
missing in recent opinions, and some are misprinted. So names, dates and neighbouring pages
are used as well, and every answer says how it was reached.
"""

import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, timedelta

from ..ingest.match import _words, same_name
from .citations import Mention

_PER_PAGE = 1500  # characters on a printed page, on the low side, to see how far a text reaches
# How a link was made, strongest first. Other links repeat one that was made in these ways.
STRENGTH = (
    "page and name", "page and year", "inside and name", "volume and name", "year and name",
    "page", "page and common name", "inside",
)  # fmt: skip
_FRONT = 4  # pages of summary and arguments before the opinions
# Early reporters printed the lawyers' arguments at length, and our texts leave them out.
_PER_PAGE_EARLY, _LAST_EARLY = 350, 107
_AGENCIES = {
    "NLRB": "National Labor Relations Board", "EPA": "Environmental Protection Agency",
    "FCC": "Federal Communications Commission", "FTC": "Federal Trade Commission",
    "SEC": "Securities and Exchange Commission", "ICC": "Interstate Commerce Commission",
    "I. C. C.": "Interstate Commerce Commission", "FPC": "Federal Power Commission",
    "FERC": "Federal Energy Regulatory Commission", "INS": "Immigration and Naturalization Service",
    "EEOC": "Equal Employment Opportunity Commission", "FEC": "Federal Election Commission",
    "FDA": "Food and Drug Administration", "FDIC": "Federal Deposit Insurance Corporation",
    "NRDC": "Natural Resources Defense Council", "NCAA": "National Collegiate Athletic Association",
    "NAACP": "National Association for the Advancement of Colored People",
    "CSC": "Civil Service Commission", "CAB": "Civil Aeronautics Board",
}  # fmt: skip
_AGENCY = re.compile("|".join(rf"\b{re.escape(short)}(?!\w)" for short in _AGENCIES))
_SAME_DAY = timedelta(days=31)  # the sources disagree on early dates by a few weeks


@dataclass(frozen=True)
class CaseNode:
    case_id: str
    name: str
    decided: date
    keys: tuple[tuple[str, int, int], ...]  # every known citation, in normal form
    listed: bool = True  # whether SCDB lists it. Other source rows are mostly one-line orders.
    size: int = 0  # length of its text


class Cases:
    def __init__(self, nodes: Iterable[CaseNode]):
        self.by_id = {node.case_id: node for node in nodes}
        self.at, volumes = defaultdict(list), defaultdict(set)
        for node in self.by_id.values():
            for reporter, volume, page in set(node.keys):
                self.at[reporter, volume, page].append(node)
                volumes[reporter, volume].add(page)
        self.starts = {volume: sorted(pages) for volume, pages in volumes.items()}
        self.by_year = defaultdict(list)
        for node in self.by_id.values():
            if node.listed:
                self.by_year[node.decided.year].append(node)

    def find(self, mention: Mention, before: date) -> tuple[str | None, str]:
        """The decision that a full citation means, and how we know."""
        name = _AGENCY.sub(lambda m: _AGENCIES[m[0]], mention.name)
        page = mention.page
        volume = (mention.reporter, mention.volume)

        def on(start: int) -> list[CaseNode]:
            nodes = self.at.get((*volume, start), ())
            return [node for node in nodes if node.decided <= before + _SAME_DAY]

        here = on(page) if page else []
        if named := self._named(here, name):
            rare = _share_rare_word(name, named.name)
            if mention.order and not (named.listed and rare):
                return None, "an order"
            return named.case_id, "page and name" if rare else "page and common name"
        # A decision of the Court can start on this page even if the sentence is about certiorari.
        listed = [node for node in here if node.listed]
        if not name and listed:
            dated = [node for node in listed if node.decided.year == mention.year]
            if len(dated) == 1:
                return dated[0].case_id, "page and year"
            return (listed[0].case_id, "page") if len(listed) == 1 else (None, "several there")
        starts = self.starts.get(volume, [])
        n = bisect_right(starts, page) if page else 0
        last = on(starts[n - 1]) if n else []
        # "United States" is a party to half of all cases, so here the other party must agree.
        if inside := self._named(
            [node for node in last if _other_party_agrees(name, node.name)], name
        ):
            return inside.case_id, "inside and name"
        if name:
            whole = [node for start in starts for node in on(start) if node.listed]
            if found := self._only(whole, name):
                return found, "volume and name"
            # Newer decisions have no U.S. page yet, and now and then a volume is misprinted.
            dated = [n for n in self.by_year[mention.year] if n.decided <= before + _SAME_DAY]
            if found := self._only(dated, name):
                return found, "year and name"
        if name.startswith("The "):
            # "The Prize Cases" and "The Wash Gray" are listed under the parties' names.
            return self.find(replace(mention, name=""), before)
        if listed and name:
            return None, "page, other name"  # one of the two is wrong, and we cannot tell which
        last = [node for node in last if node.listed]
        if len(last) == 1 and not name and not here and not mention.order:
            per_page = _PER_PAGE_EARLY if mention.volume <= _LAST_EARLY else _PER_PAGE
            if page - starts[n - 1] <= _FRONT + last[0].size / per_page:
                return last[0].case_id, "inside"
        return None, "an order" if mention.order or (here and not name) else "not found"

    def containing(self, mention: Mention, among: Iterable[str]) -> str | None:
        """Which of the decisions already cited has the page of a short citation.

        Without a page, as in "576 U. S., at ___", the name decides, or there is only one.
        """
        found = [
            (page, case_id)
            for case_id in among
            for reporter, volume, page in self.by_id[case_id].keys
            if (reporter, volume) == (mention.reporter, mention.volume)
        ]
        if mention.page:
            return max((x for x in found if x[0] <= mention.page), default=(0, None))[1]
        named = {i for _, i in found if same_name(mention.name, self.by_id[i].name) != "none"}
        for choice in (named, {i for _, i in found}):
            if len(choice) == 1:
                return choice.pop()
        return None

    @staticmethod
    def _only(nodes: list[CaseNode], name: str) -> str | None:
        """The one decision with both parties, if there is just one name that fits."""
        both = [
            node
            for node in nodes
            if same_name(name, node.name) == "both"
            # "The Venus" looks like a misspelling of "The Venice", so one name must agree fully.
            and (" v. " in name or _share_rare_word(name, node.name))
        ]
        return _best(both).case_id if len({node.name.upper() for node in both}) == 1 else None

    @staticmethod
    def _named(nodes: list[CaseNode], name: str) -> CaseNode | None:
        if not name:
            return None
        how = {node.case_id: same_name(name, node.name) for node in nodes}
        if both := [node for node in nodes if how[node.case_id] == "both"]:
            return _best(both)
        # One party is not enough for a one-line order that happens to be on the page.
        one = [node for node in nodes if how[node.case_id] == "one" and node.listed]
        return _best(one) if one else None


def _share_rare_word(a: str, b: str) -> bool:
    (rare_a, _), (rare_b, _) = _words(a), _words(b)
    return bool(rare_a & rare_b)


def _other_party_agrees(a: str, b: str) -> bool:
    return _share_rare_word(a, b) or same_name(a, b) == "both"


def _best(nodes: list[CaseNode]) -> CaseNode:
    return max(nodes, key=lambda node: (node.listed, node.size, node.case_id))


@dataclass(frozen=True)
class Link:
    mention: Mention
    case_id: str | None
    how: str


def link(mentions: list[Mention], cases: Cases, citing: str, decided: date) -> list[Link]:
    """Follow an opinion from start to end, since "supra" and "Id." look back."""
    links: list[Link] = []
    cited: list[str] = []  # in order of last mention
    for mention in mentions:
        case_id, how = _one(mention, cases, decided, links, cited)
        if case_id == citing:
            case_id, how = None, "itself"
        links.append(Link(mention, case_id, how))
        if case_id:
            if case_id in cited:
                cited.remove(case_id)
            cited.append(case_id)
    return links


def _one(mention, cases, decided, links, cited) -> tuple[str | None, str]:
    if mention.form == "other":
        return None, "other court"
    if mention.form == "full":
        case_id, how = cases.find(mention, decided)
        if not case_id and mention.parallel and links[-1].case_id:
            return links[-1].case_id, "beside another"
        return case_id, how
    if mention.form == "short":
        if found := cases.containing(mention, cited):
            return found, "short form"
        return cases.find(mention, decided)
    if mention.form == "supra":
        names = {x: cases.by_id[x].name for x in reversed(cited)} if mention.name else {}
        alike = [x for x, name in names.items() if same_name(mention.name, name) != "none"]
        if not alike:
            return None, "supra to something else"
        # The latest one, unless the words fit another one better.
        words = frozenset().union(*_words(mention.name))
        return max(alike, key=lambda x: len(words & frozenset().union(*_words(names[x])))), "supra"
    if mention.page:
        case_id, how = cases.find(mention, decided)
        if case_id and (mention.name or how == "page"):
            return case_id, how
        if mention.name:  # "Ex parte Alpha, 94 U. S. 418; Ex parte Beta, id. 350"
            return None, "id of something else"
    last = links[-1] if links else None
    return (last.case_id, "id") if last and last.case_id else (None, "id of something else")
