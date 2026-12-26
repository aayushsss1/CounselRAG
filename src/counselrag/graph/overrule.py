"""Ask a small open model which decisions a sentence such as "They are now overruled" is about.

The model picks from a list of lettered decisions. Two other ways were worse on development cases:
with a free answer it invented decisions, and with one yes-or-no question for each decision it said
yes to nearly every decision nearby.

The model runs on this computer through Ollama. It is never Claude, because Claude is one of the
systems that the benchmark compares.
"""

import json
import math
import re
import urllib.request

MODEL = "qwen3.5:4b"
PROMPT = "overrule-5"  # stored with every link; raise it when the words below change
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_URL = "http://localhost:11434/api/chat"

SYSTEM = """You read passages from opinions of the United States Supreme Court. The decisions in \
a passage have letters, such as [A]. One sentence stands between ** and **. It says that something \
was overruled.

Say which of the lettered decisions the sentence calls overruled. Words such as "it", "that case", \
"both cases" or "these decisions" stand for decisions named shortly before, usually the last ones \
that were criticized. Most sentences are about one decision only.

Answer with the letter, or with several letters if the sentence is about several decisions, such \
as "B" or "A, C". Answer "None" if the sentence is about a motion, an objection, a lower court, or \
a decision without a letter, or if it speaks of overruling in general."""

# Some models come with a penalty for words that were used before. Here the letters have to be used
# again, and with the penalty the model wrote "E" where its own first choice was "A".
OPTIONS = {
    "temperature": 0, "seed": 1, "num_ctx": 4096, "num_predict": 14,
    "presence_penalty": 0, "repeat_penalty": 1,
}  # fmt: skip


def _post(body: dict) -> dict:
    data = json.dumps(body | {"stream": False, "keep_alive": "10m"}).encode()
    request = urllib.request.Request(_URL, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def ask(passage: str, opinion: str, sentence: str, model: str = MODEL) -> dict[str, float]:
    """The letters that the model picks, each with the chance that the model gave it."""
    question = f'From {opinion}:\n\n{passage}\n\nThe sentence: "{sentence[:600]}"\nOverruled:'
    answer = _post({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ],
        "think": False,
        "logprobs": True,
        "options": OPTIONS,
    })  # fmt: skip
    return picked([(x["token"], x["logprob"]) for x in answer["logprobs"]])


def picked(words: list[tuple[str, float]]) -> dict[str, float]:
    """The letters in an answer such as "A, C". Anything else, such as "None" or "A decision
    without a letter", picks nothing."""
    found: dict[str, float] = {}
    for word, logprob in words:
        for letter in re.sub(r"[\s\[\],.;\"]|and\b|<\|\w+\|>", "", word):
            if letter not in LETTERS:
                return {}
            found.setdefault(letter, round(math.exp(logprob), 4))
    return found
