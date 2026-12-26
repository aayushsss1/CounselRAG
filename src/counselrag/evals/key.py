"""Turn the official table into answer-key entries, and divide them into development and test.

The key is built before any overruling extraction exists. Functions here return entries.
Commands that use them print totals, or development entries only.
"""

import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date

from ..ingest.match import cite_key, same_name
from ..ingest.official_table import Listed, Row


@dataclass(frozen=True)
class Case:
    """A decision from the pipeline, or a source row that SCDB does not cover."""

    case_id: str
    name: str
    decided: date
    cite: str = ""
    docket: str = ""


@dataclass(frozen=True)
class Overruled:
    """An overruled case, with every decision the table says overruled it."""

    case_id: str
    cite: str
    name: str
    year: int
    by: tuple[str, ...]  # case ids, or the printed citation if we do not hold the decision
    by_names: tuple[str, ...]
    by_years: tuple[int, ...]
    in_part: bool
    group: str = ""
    part: str = ""  # "dev" or "test"


class Finder:
    """Looks up a listed decision by citation, or by docket number and name if it has none."""

    def __init__(self, cases: Iterable[Case]):
        self.cases = list(cases)
        self.by_cite, self.by_docket = defaultdict(list), defaultdict(list)
        for case in self.cases:
            if key := cite_key(case.cite):
                self.by_cite[key].append(case)
            if case.docket:
                self.by_docket[case.docket.strip()].append(case)

    def find(self, listed: Listed) -> Case | None:
        if listed.cite:
            found = self.by_cite[cite_key(listed.cite)]
        else:
            found = [
                case
                for number in listed.docket.split()
                for case in self.by_docket[number]
                if abs(case.decided.year - listed.year) <= 1
                and same_name(case.name, listed.name) != "none"
            ]
        if len(found) < 2:
            return found[0] if found else None
        order = ["both", "one", "none"]  # several short decisions can start on one page
        ranked = sorted(found, key=lambda case: order.index(same_name(case.name, listed.name)))
        first, second = (same_name(case.name, listed.name) for case in ranked[:2])
        return ranked[0] if first != second else None


def build_entries(rows: Iterable[Row], finder: Finder, cutoff: date) -> list[Overruled]:
    """One entry for each case overruled by the cutoff, whoever overruled it and how often."""
    links = defaultdict(list)
    for row in rows:
        overruling = finder.find(row.overruling)
        decided = overruling.decided if overruling else date(row.overruling.year, 12, 31)
        if decided > cutoff:
            continue
        for listed in row.overruled:
            links[listed.cite].append((listed, row.overruling, overruling))
    entries = []
    for cite, found in links.items():
        listed = found[0][0]
        case = finder.find(listed)
        entries.append(
            Overruled(
                case_id=case.case_id if case else f"cite:{cite}",
                cite=cite,
                name=listed.name,
                year=case.decided.year if case else listed.year,
                by=tuple(c.case_id if c else f"cite:{o.cite or o.docket}" for _, o, c in found),
                by_names=tuple(o.name for _, o, _ in found),
                by_years=tuple(c.decided.year if c else o.year for _, o, c in found),
                in_part=all(item.in_part for item, _, _ in found),
            )
        )
    return add_groups(entries)


def add_groups(entries: list[Overruled]) -> list[Overruled]:
    """Cases that share an overruling decision, directly or through others, form one group.

    A decision that overruled one case and was itself overruled joins the two as well.
    """
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for entry in entries:
        for other in entry.by:
            parent[root(entry.case_id)] = root(other)
    first: dict[str, str] = {}
    for entry in sorted(entries, key=lambda e: (e.year, e.cite)):
        first.setdefault(root(entry.case_id), f"g-{entry.cite.replace(' U.S. ', '-')}")
    return [replace(entry, group=first[root(entry.case_id)]) for entry in entries]


def is_mentioned(name: str, text: str) -> bool:
    """Whether a text names a case, allowing for shortened party names ("Austin v. Michigan")."""
    name, text = (re.sub(r"\bU\.? ?S\.?(?=\s|$|[,;:)*])", "United States", x) for x in (name, text))
    sides = re.split(r"\s+v\.\s+", name, maxsplit=1)
    if len(sides) != 2:
        return len(name) > 8 and name.lower() in text.lower()
    left = [w for w in re.findall(r"[\w’'\-]+", sides[0]) if len(w) > 2]
    right = [w for w in re.findall(r"[\w’'\-]+", sides[1]) if len(w) > 2]
    if not left or not right:
        return False
    pattern = rf"(?i)\b(?:{'|'.join(map(re.escape, left))})\W+(?:v|vs)\.?\s+(?:[\w.’']+\s+){{0,3}}?"
    return bool(re.search(pattern + rf"{re.escape(right[0])}\b", text))


def seen_groups(entries: Iterable[Overruled], cites: set[str], texts: list[str]) -> set[str]:
    """Groups that someone working on the extractor has already seen, so cannot be a test."""
    seen = set()
    text = "\n".join(texts)
    for entry in entries:
        named = is_mentioned(entry.name, text) or any(is_mentioned(n, text) for n in entry.by_names)
        if entry.cite in cites or re.search(rf"\b{re.escape(entry.cite)}\b", text) or named:
            seen.add(entry.group)
    return seen


def divide(entries: list[Overruled], seen: set[str], dev_groups: int, seed: int) -> list[Overruled]:
    """Send every seen group to development, and fill up to ``dev_groups`` at random.

    The random part is drawn evenly over time, so that development is not mostly recent.
    """
    groups = {entry.group: entry.year for entry in sorted(entries, key=lambda e: -e.year)}
    rng = random.Random(seed)
    rest = sorted(set(groups) - seen, key=lambda g: (groups[g], g))
    wanted = max(0, dev_groups - len(seen))
    size = len(rest) / wanted if wanted else 0
    drawn = {
        rng.choice(rest[int(i * size) : max(int(i * size) + 1, int((i + 1) * size))])
        for i in range(wanted)
    }
    dev = seen | drawn
    return [replace(e, part="dev" if e.group in dev else "test") for e in entries]


def summary(entries: Iterable[Overruled]) -> dict:
    """Totals that are safe to print."""
    entries = list(entries)
    groups = {e.group: e.part for e in entries}
    return {
        "cases": len(entries),
        "groups": len(groups),
        "cases_by_part": dict(Counter(e.part for e in entries)),
        "groups_by_part": dict(Counter(groups.values())),
        "in_part": sum(e.in_part for e in entries),
        "overruled_more_than_once": sum(len(e.by) > 1 for e in entries),
        "not_in_scdb": sum(not re.match(r"\d{4}-\d{3}$", e.case_id) for e in entries),
    }
