"""Vector search: find passages that mean the same in other words."""

from collections.abc import Iterator, Sequence

import numpy as np

from .keywords import best
from .models import Embedder
from .store import Passages

PART = 4096  # passages in one file, about a minute of work


def with_headings(passages: Passages, rows: Sequence[int]) -> list[str]:
    """What the model reads."""
    both = zip(passages.headings(rows), passages.texts(rows), strict=True)
    return [f"{heading}\n{text}" for heading, text in both]


def build(passages: Passages, name: str, embedder: Embedder) -> Iterator[int]:
    """Embed all passages in parts. After each part, say how many passages are done.

    It can be stopped at any time. The next run skips the parts that are there already.
    """
    folder = passages.folder / "vectors" / name
    if folder.exists():
        passages.check(folder, model=embedder.id)
    else:
        folder.mkdir(parents=True)
        passages.sign(folder, model=embedder.id)
    for start in range(0, len(passages), PART):
        rows = range(start, min(start + PART, len(passages)))
        path = folder / f"{start:07}.npy"
        if not path.exists():
            vectors = embedder.passages(with_headings(passages, rows))
            unfinished = folder / "unfinished"
            with unfinished.open("wb") as file:
                np.save(file, vectors.astype(np.float16))
            unfinished.rename(path)
        yield rows.stop


class Vectors:
    """Compares the question with every passage, which takes a fraction of a second for half a
    million. A shortcut that skips most of them could miss the right one."""

    def __init__(self, parts: Sequence[np.ndarray], embedder: Embedder):
        self._parts, self._embedder = parts, embedder

    @classmethod
    def load(cls, passages: Passages, name: str, embedder: Embedder) -> "Vectors":
        """The vectors stay on disk, to leave memory for the language model."""
        folder = passages.folder / "vectors" / name
        passages.check(folder, model=embedder.id)
        parts = [np.load(path, mmap_mode="r") for path in sorted(folder.glob("*.npy"))]
        done = sum(len(part) for part in parts)
        if done != len(passages):
            raise ValueError(f"{folder} has {done} of {len(passages)} passages so far.")
        return cls(parts, embedder)

    def search(self, query: str, allowed: np.ndarray, n: int) -> np.ndarray:
        """The best rows first."""
        wanted = self._embedder.query(query).astype(np.float32)
        scores = np.concatenate([part.astype(np.float32) @ wanted for part in self._parts])
        return best(scores, allowed, n)
