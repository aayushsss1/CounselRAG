"""Look for overruling decisions that the official table leaves out.

The table credits the end of Plessy v. Ferguson to a case of 1983 and not to Brown v. Board of
Education. An answer key without Brown would mark a correct answer wrong. Candidates come from
later opinions that say who overruled a case, and from names that both readers gave. Two more
readers then judge each candidate from what the decision itself says.
"""

import re
from collections.abc import Iterable
from dataclasses import replace

from . import cites
from .key import Overruled, add_groups
from .reading import Opinion, short_names

# "Alpha v. Beta, 800 U.S. 1 (1900), overruled, Gamma v. Delta, 850 U.S. 1", or "overruled by"
_CREDIT = re.compile(r"(?i)\b(?:overruled|repudiated)\s*(?:in part)?\s*(?:,|by|in)\s")


def credited(opinions: Iterable[Opinion], cite: str) -> set[str]:
    """Citations of the decisions that these opinions say overruled a case."""
    found = set()
    for opinion in opinions:
        cited = list(cites.find(opinion.text))
        for n, place in enumerate(cited):
            if place.cite != cite:
                continue
            # Only the next citation: further on, "overruled by" may be about another case.
            for other in cited[n + 1 : n + 2]:
                between = opinion.text[place.end : other.start]
                near = other.cite != cite and len(between) <= 260 and ";" not in between
                if near and _CREDIT.search(between):
                    found.add(other.cite)
    return found


def same_case(said: str, name: str) -> bool:
    """Whether a reader's note such as "Gamma v. Delta (1950)" means a decision."""
    ours, theirs = (set(map(str.lower, short_names(x))) for x in (name, said))
    return bool(ours) and ours <= theirs


def add(entries: list[Overruled], corrections: list[dict]) -> list[Overruled]:
    """Accept the confirmed decisions as answers too. Groups are joined again, because two
    cases with one overruling decision must stay in the same part."""
    more: dict[str, list[dict]] = {}
    for correction in corrections:
        more.setdefault(correction["case_id"], []).append(correction)
    corrected = []
    for entry in entries:
        by = list(zip(entry.by_years, entry.by, entry.by_names, strict=True))
        by += [(c["year"], c["by"], c["name"]) for c in more.get(entry.case_id, ())]
        years, ids, names = zip(*sorted(set(by)), strict=True)
        corrected.append(replace(entry, by=ids, by_names=names, by_years=years))
    joined = add_groups(corrected)
    dev = {entry.group for entry in joined if entry.part == "dev"}
    return [replace(e, part="dev" if e.group in dev else e.part) for e in joined]
