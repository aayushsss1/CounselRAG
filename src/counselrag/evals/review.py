"""Make a page on which the owner settles doubtful labels and spot-checks others.

The page is one local file with no outside links, because it shows sealed test answers.
"""

import html
import json
import random
import re
from collections.abc import Iterable

from . import cites
from .reading import COURT, short_names, strength

CHOICES = {
    "overruled": "Yes, overruled",
    "overruled_in_part": "Yes, but only in part",
    "rejected_without_saying_so": "Dropped without saying so",
    "not_overruled": "No",
    "cannot_tell": "Can't tell from this",
}
SHOWN, SHORT = 2, 700  # passages in view, and characters in each
FULL = 4  # passages in full below them
_KEYWORDS = re.compile(r"(?i)\b(overrul\w*|overturn\w*|disapprov\w*|repudiat\w*|no longer)\b")

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label check</title>
<style>
:root { color-scheme: light dark; --line: #8886; --soft: #8881; --accent: #2563eb; }
body { font: 17px/1.55 system-ui, sans-serif; max-width: 46rem; margin: 0 auto; padding: 1rem; }
header { position: sticky; top: 0; background: Canvas; border-bottom: 1px solid var(--line);
  padding: .6rem 0; display: flex; gap: 1rem; align-items: center; justify-content: space-between; }
article { border-bottom: 1px solid var(--line); padding: 1.5rem 0; }
h1 { font-size: 1.4rem; } h2 { font-size: 1.15rem; margin: 0 0 .5rem; }
blockquote { margin: .4rem 0 1rem; padding: .7rem .9rem; background: var(--soft);
  border-radius: 6px; white-space: pre-line; }
.from { font-size: .9rem; margin: 0; } .separate { font-weight: 600; }
mark { background: #fde047; color: #111; }
fieldset { border: 0; padding: 0; margin: 0; display: flex; flex-wrap: wrap; gap: .5rem; }
label { border: 1px solid var(--line); border-radius: 6px; padding: .4rem .7rem; cursor: pointer; }
label:has(:checked) { border-color: var(--accent); outline: 1px solid var(--accent); }
details { margin-bottom: 1rem; } summary { cursor: pointer; }
textarea { width: 100%; box-sizing: border-box; font: inherit; margin-top: .6rem; }
button { font: inherit; padding: .4rem .9rem; cursor: pointer; }
</style></head><body>
<header><span id="count" aria-live="polite"></span>
<button id="save" type="button">Save answers</button></header>
<h1>Did the Supreme Court overrule the earlier case?</h1>
<p>Judge only from the passages shown. "Can't tell" is a good answer when it is true.
A dissent or concurrence cannot overrule a case, but it can report that the Court did.
<b>Before you answer "No" or "Can't tell", open "Longer passages"</b>, because the two passages
in view are short extracts chosen by a program.
Your answers are kept in this browser as you go. When you finish, or want to stop, press
<b>Save answers</b>.</p>
<main>__ITEMS__</main>
<script>
const key = "label-check-__VERSION__", saved = JSON.parse(localStorage.getItem(key) || "{}");
const items = [...document.querySelectorAll("article")];
function show() {
  const done = items.filter(a => saved[a.id]?.answer).length;
  document.getElementById("count").textContent = `${done} of ${items.length} answered`;
}
for (const a of items) {
  const old = saved[a.id] || {};
  if (old.answer) a.querySelector(`input[value="${old.answer}"]`).checked = true;
  a.querySelector("textarea").value = old.note || "";
  a.addEventListener("input", () => {
    const picked = a.querySelector("input:checked");
    saved[a.id] = { answer: picked ? picked.value : "", note: a.querySelector("textarea").value };
    localStorage.setItem(key, JSON.stringify(saved));
    show();
  });
}
document.getElementById("save").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(saved, null, 1)]));
  link.download = "label-check-answers.json";
  link.click();
});
show();
</script></body></html>
"""


def pick(look_again: list[dict], settled: list[dict], spot_checks: int, seed: int) -> list[dict]:
    """Every doubtful item, mixed with a random sample of settled ones.

    The page does not say which is which, so the spot-checks are a fair test of the readers.
    """
    rng = random.Random(seed)
    chosen = [*look_again, *rng.sample(settled, min(spot_checks, len(settled)))]
    rng.shuffle(chosen)
    return chosen


def page(items: Iterable[dict], version: str) -> str:
    return _PAGE.replace("__VERSION__", html.escape(version)).replace(
        "__ITEMS__", "\n".join(_article(item) for item in items)
    )


def _article(item: dict) -> str:
    """Two passages chosen by a fixed rule, in date order, and the full text below them.

    The page never says which passage a reader relied on or what they answered, only makes
    sure that it can be found below. Every item has the same layout, open or settled.
    """
    about = item["cite"], item["name"]
    order = sorted(item["excerpts"], key=lambda x: x["decided"], reverse=True)
    order.sort(
        key=lambda x: (
            strength(x["text"], *about),
            not _names_case(x["text"], *about),
            x["opinion"] not in COURT,
        )
    )
    shown = order[:SHOWN]
    claimed = [x for x in order if x["later_id"] == item.get("claimed_by")]
    if claimed and not any(x in shown for x in claimed):
        shown[-1] = claimed[0]  # what the listed decision itself says is always in view
    shown.sort(key=lambda x: x["decided"])
    passages = "".join(_passage({**x, "text": shorten(x["text"], *about)}) for x in shown)
    evidence = [item["excerpts"][n] for n in item.get("evidence", [])]
    full = []
    for x in evidence + shown + order:
        if x not in full and len(full) < FULL:
            full.append(x)
    full.sort(key=lambda x: x["decided"])
    passages += "<details><summary>Longer passages</summary>"
    passages += "".join(_passage(x) for x in full) + "</details>"
    choices = "".join(
        f'<label><input type="radio" name="{item["item"]}" value="{value}"> {text}</label>'
        for value, text in CHOICES.items()
    )
    title = (
        f"{html.escape(html.unescape(item['name']))} ({item['year']}), {html.escape(item['cite'])}"
    )
    return (
        f'<article id="{item["item"]}"><h2>{title}</h2>{passages}'
        f'<fieldset aria-label="Was {title} overruled?">{choices}</fieldset>'
        f'<textarea rows="1" aria-label="Note (optional)" placeholder="Note (optional)"></textarea>'
        "</article>"
    )


def _names_case(text: str, cite: str, name: str) -> bool:
    return bool(cites.places(text, cite)) or any(
        re.search(rf"\b{re.escape(n)}\b", text) for n in short_names(name)
    )


def shorten(text: str, cite: str, name: str) -> str:
    """The part of a passage around the case, and the overruling word nearest to it."""
    if len(text) <= SHORT:
        return text
    names = "|".join(re.escape(n) for n in short_names(name))
    places = cites.places(text, cite)
    places += [m.start() for m in re.finditer(rf"\b(?:{names})\b", text)] if names else []
    words = [m.start() for m in _KEYWORDS.finditer(text)]
    if places and words:
        a, b = min(((p, w) for p in places for w in words), key=lambda x: abs(x[0] - x[1]))
        middle = (a + b) // 2 if abs(a - b) < SHORT else b
    else:
        middle = (places or words or [0])[0]
    start = max(0, min(middle - SHORT // 2, len(text) - SHORT))
    end = min(len(text), start + SHORT)
    while start and not text[start - 1].isspace():
        start += 1
    while end < len(text) and not text[end].isspace():
        end -= 1
    before, after = ("… " if start else ""), (" …" if end < len(text) else "")
    return before + text[start:end].strip() + after


def _passage(x: dict) -> str:
    return (
        f'<p class="from">{html.escape(html.unescape(x["later_case"]))} ({x["decided"][:4]}), '
        f"{_speaker(x['opinion'])}</p><blockquote>{_highlight(x['text'])}</blockquote>"
    )


def _speaker(kind: str) -> str:
    if kind in ("majority", "plurality"):
        return "the Court's opinion" if kind == "majority" else "the leading opinion"
    if kind in ("combined_unsplit", "unknown"):
        return '<span class="separate">speaker unclear</span>'
    names = {"dissent": "a dissent", "concurrence": "a concurrence"}
    return f'<span class="separate">{names.get(kind, "a partly dissenting opinion")}</span>'


def _highlight(text: str) -> str:
    """Some source text still has web codes such as "&amp;", which are decoded first."""
    return _KEYWORDS.sub(r"<mark>\1</mark>", html.escape(html.unescape(text)))


def read_answers(text: str) -> dict[str, dict]:
    found = json.loads(text)
    wrong = [k for k, v in found.items() if v.get("answer") not in {*CHOICES, ""}]
    if wrong:
        raise ValueError(f"unknown answers for items {wrong}")
    return {k: v for k, v in found.items() if v["answer"]}
