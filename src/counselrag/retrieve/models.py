"""The open-weight models that text search can use, all from Hugging Face.

To try another one, add a line here. Every model is pinned to a revision, has a permissive
licence and runs without code from its author. The final choice is made on development questions.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    source: str
    revision: str
    licence: str
    before_query: str = ""  # some models expect a word that says what kind of text follows
    before_passage: str = ""


EMBEDDERS = {
    "granite-small": Model(
        "ibm-granite/granite-embedding-small-english-r2",
        "2ab6fa8ea2d674564defd37171ae19079b864b33",
        "Apache-2.0",
    ),
    "bekko": Model(
        "hotchpotch/bekko-embedding-v1-a25m", "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c", "MIT"
    ),
    "free-law": Model(  # trained on opinions of American courts
        "freelawproject/modernbert-embed-base_finetune_512",
        "04f0141fbc045122439d28d51ba670f3091e9ed8",
        "CC0-1.0",
        "search_query: ",
        "search_document: ",
    ),
}
RERANKERS = {
    "ettin-32m": Model(
        "cross-encoder/ettin-reranker-32m-v1",
        "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd",
        "Apache-2.0",
    ),
    "ettin-68m": Model(
        "cross-encoder/ettin-reranker-68m-v1",
        "d166fa88ddde3c42bc3ee92f7df476d941c8204a",
        "Apache-2.0",
    ),
}


def _load(kind: str, model: Model):
    """Load a model. The imports are here because these packages are large and optional."""
    import sentence_transformers
    import torch

    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return getattr(sentence_transformers, kind)(
        model.source,
        revision=model.revision,
        device=device,
        trust_remote_code=False,
        # Half precision is about 15% faster on the graphics chip and gives the same vectors.
        model_kwargs={"dtype": torch.float16 if device == "mps" else torch.float32},
    )


class Embedder:
    """Turns texts into vectors of length one, so that a dot product compares them."""

    def __init__(self, name: str, batch: int = 32):
        self._model, self._batch = EMBEDDERS[name], batch
        self._loaded = _load("SentenceTransformer", self._model)
        self.id = f"{self._model.source} {self._model.revision}"

    def passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self._model.before_passage + text for text in texts])

    def query(self, text: str) -> np.ndarray:
        return self._encode([self._model.before_query + text])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self._loaded.encode(texts, batch_size=self._batch, normalize_embeddings=True)


class Reranker:
    """Reads the question and a passage together, which is slower than comparing vectors."""

    def __init__(self, name: str):
        self._loaded = _load("CrossEncoder", RERANKERS[name])

    def scores(self, query: str, passages: Sequence[str]) -> np.ndarray:
        return self._loaded.predict([(query, passage) for passage in passages], batch_size=16)
