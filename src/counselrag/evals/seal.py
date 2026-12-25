"""Fix the final labels and the split, and publish a fingerprint of the sealed part."""

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from . import key
from .answers import SAYS_OVERRULED


def final_labels(
    items: list[dict], status: dict[str, str], owner: dict[str, dict]
) -> tuple[dict[str, str], Counter]:
    """A label for each case, and how often the owner agreed when spot-checking settled items.

    Any case on which the owner and the readers differ becomes "contested". It is published
    and scored as a separate group, and never counts in the main result.
    """
    found: dict[str, set[str]] = {}
    checks = Counter()
    for item in items:
        number, kind = item["item"], item["kind"]
        state = status[number]
        said = owner.get(number, {}).get("answer")
        agrees = said and (said in SAYS_OVERRULED) == (kind == "overruled")
        if state == "settled" and said:
            checks["agreed" if agrees else "differed"] += 1
        if state == "settled":
            label = "contested" if said and not agrees else kind
        elif state == "owner":
            if not said:
                raise ValueError(f"item {number} still needs the owner's answer")
            label = kind if agrees else "contested"
        else:
            label = "excluded"
        found.setdefault(item["case_id"], set()).add(label)
    order = ("contested", "overruled", "control", "excluded")
    labels = {}
    for case_id, seen in found.items():
        # A case can have two items, if two decisions are said to have overruled it. One
        # confirmed overruling is enough.
        labels[case_id] = "overruled" if "overruled" in seen else min(seen, key=order.index)
    return labels, checks


def records(
    entries: list[key.Overruled], pairs: list[dict], labels: dict[str, str], about: dict[str, dict]
) -> list[dict]:
    """The answer key: overruled cases, and controls with the group and part of their match."""
    found = []
    by_case = {entry.case_id: entry for entry in entries}
    for entry in entries:
        label = labels.get(entry.case_id, "excluded")
        if label == "excluded":
            continue
        found.append(
            {
                "cite": entry.cite, "name": entry.name, "year": entry.year, "label": label,
                "by": [about.get(i, {}).get("cite") or i.removeprefix("cite:") for i in entry.by],
                "by_names": list(entry.by_names), "by_years": list(entry.by_years),
                "in_part": entry.in_part, "group": entry.group, "part": entry.part,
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
    entries: list[key.Overruled], cites: set[str], texts: list[str], dev_groups: int, seed: int
) -> list[key.Overruled]:
    """Repeat the split at the end, so that cases seen while building the key count as seen."""
    entries = [replace(entry, part="") for entry in entries]
    return key.divide(entries, key.seen_groups(entries, cites, texts), dev_groups, seed)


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
