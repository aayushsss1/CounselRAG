"""Fix the final labels and the split, and publish a fingerprint of the sealed part."""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import replace
from pathlib import Path

from . import key
from .answers import SAYS_OVERRULED

# How to refer to a decision: recent ones are not in the U.S. Reports yet. For DuckDB.
CITE = "coalesce(nullif(k.us_cite, ''), nullif(k.sct_cite, ''), 'No. ' || k.docket)"


def plain_name(name: str) -> str:
    """One style for all names, because the source of a name could give its label away."""
    return re.sub(r"\s+", " ", name.replace("’", "'").replace("‘", "'")).strip()


def final_labels(
    items: list[dict], status: dict[str, str], owner: dict[str, dict]
) -> tuple[dict[str, str], Counter]:
    """A label for each case, and how often the owner agreed when spot-checking settled items.

    Any case that the owner does not confirm becomes "contested". It is published
    and scored as a separate group, and never counts in the main result.
    """
    found: dict[str, set[str]] = {}
    checks = Counter()
    for item in items:
        number, kind = item["item"], item["kind"]
        state = status[number]
        if state == "repeat":
            continue
        said = owner.get(number, {}).get("answer")
        agrees = said in SAYS_OVERRULED if kind == "overruled" else said == "not_overruled"
        if state == "settled" and said:
            unsure = said == "cannot_tell"
            checks["agreed" if agrees else "unsure" if unsure else "differed"] += 1
        if state == "settled":
            label = "contested" if said and not agrees else kind
        elif state == "owner":
            if not said:
                raise ValueError(f"item {number} still needs the owner's answer")
            label = kind if agrees else "contested"
        elif state in ("excluded", "no passage"):
            label = "excluded"
        else:
            raise ValueError(f"item {number} is not finished: {state}")
        found.setdefault(item["case_id"], set()).add(label)
    order = ("contested", "overruled", "control", "excluded")
    labels = {}
    for case_id, seen in found.items():
        # A case can have two items, if two decisions are said to have overruled it. One
        # confirmed overruling is enough.
        labels[case_id] = "overruled" if "overruled" in seen else min(seen, key=order.index)
    return labels, checks


def records(
    entries: list[key.Overruled],
    pairs: list[dict],
    labels: dict[str, str],
    about: dict[str, dict],
    corrections: Iterable[dict] = (),
    unsure: Collection[str] = (),
) -> list[dict]:
    """The answer key: overruled cases, and controls with the group and part of their match.

    Names come from ``about`` for both kinds. ``corrections`` are overruling decisions that the
    official table lacks. In ``unsure`` cases, a reader saw another one that was not confirmed.
    """
    added = {}
    for c in corrections:
        by = about.get(c["by"], {}).get("cite") or c["by"]
        added.setdefault(c["case_id"], []).append({"by": by, "quote": c["quote"]})
    found = []
    by_case = {entry.case_id: entry for entry in entries}
    paired = {p["overruled"] for p in pairs if labels.get(p["control"]) == "control"}
    for entry in entries:
        label = labels.get(entry.case_id, "excluded")
        if label == "excluded":
            continue
        found.append(
            {
                "cite": entry.cite, "year": entry.year, "label": label,
                "name": about.get(entry.case_id, {}).get("name") or plain_name(entry.name),
                "by": [about.get(i, {}).get("cite") or i.removeprefix("cite:") for i in entry.by],
                "by_names": [
                    about.get(i, {}).get("name") or plain_name(name)
                    for i, name in zip(entry.by, entry.by_names, strict=True)
                ],
                "by_years": list(entry.by_years),
                "not_in_table": added.get(entry.case_id, []),
                "overruler_unsure": entry.case_id in unsure,
                "in_part": entry.in_part, "group": entry.group, "part": entry.part,
                "paired": entry.case_id in paired,
            }
        )  # fmt: skip
    for pair in pairs:
        match = by_case[pair["overruled"]]
        label = labels.get(pair["control"], "excluded")
        if label == "excluded" or labels.get(match.case_id) != "overruled":
            continue  # without its overruled case, a control would unbalance the two sides
        found.append(
            {
                **about[pair["control"]], "label": label, "matched_to": match.cite,
                "as_of": pair["as_of"], "hard": pair["hard"],
                "group": match.group, "part": match.part,
            }
        )  # fmt: skip
    return found


def divide_again(
    entries: list[key.Overruled],
    controls: list[dict],
    cites: set[str],
    texts: list[str],
) -> list[key.Overruled]:
    """Move groups seen while building the key to development. Nothing ever moves back.

    ``controls`` gives the citation, the name and the matched overruled case of each control.
    """
    seen = {entry.group for entry in entries if entry.part == "dev"}
    seen |= key.seen_groups(entries, cites, texts)
    text, group = "\n".join(texts), {entry.case_id: entry.group for entry in entries}
    for control in controls:
        cite = control["cite"]
        named = key.is_mentioned(control["name"], text)
        if named or cite in cites or re.search(rf"\b{re.escape(cite)}\b", text):
            seen.add(group[control["overruled"]])
    return [replace(e, part="dev" if e.group in seen else "test") for e in entries]


def write(found: list[dict], sealed: Path, public: Path, extra: dict) -> dict:
    """Development cases go to the repository. Of the test cases it gets only a fingerprint."""
    public.mkdir(parents=True, exist_ok=True)
    files = {}
    for part, folder in (("test", sealed), ("dev", public)):
        chosen = sorted((r for r in found if r["part"] == part), key=lambda r: r["cite"])
        text = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in chosen)
        (folder / f"{part}.jsonl").write_text(text, "utf-8")
        files[part] = {
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "labels": dict(sorted(Counter(r["label"] for r in chosen).items())),
            "groups": len({r["group"] for r in chosen}),
        }
    seal = {**files, **extra}
    for folder in (sealed, public):
        (folder / "SEAL.json").write_text(json.dumps(seal, indent=2) + "\n", "utf-8")
    return seal
