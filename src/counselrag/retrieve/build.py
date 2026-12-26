"""Build what text search needs, in this order:

    python -m counselrag.retrieve.build passages                  # seconds
    python -m counselrag.retrieve.build keywords                  # about three minutes
    python -m counselrag.retrieve.build vectors --model NAME      # hours; can stop and continue
    python -m counselrag.retrieve.build estimate --model NAME     # how many hours, and the size

Everything goes to ``data/passages``. The names of the models are in ``models.py``.
"""

import argparse
import random
import time
from pathlib import Path

from . import keywords, vectors
from .models import EMBEDDERS, Embedder
from .store import Passages, write_passages


def estimate(passages: Passages, embedder: Embedder, sample: int) -> str:
    rows = random.Random(0).sample(range(len(passages)), min(sample, len(passages)))
    texts = vectors.with_headings(passages, rows)
    embedder.passages(texts[:64])  # the first call is slow
    started = time.perf_counter()
    found = embedder.passages(texts)
    speed = len(rows) / (time.perf_counter() - started)
    return (
        f"{speed:.0f} passages a second, {found.shape[1]} numbers each. "
        f"All {len(passages):,}: {len(passages) / speed / 3600:.1f} hours, "
        f"{len(passages) * found.shape[1] * 2 / 1e6:.0f} MB."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["passages", "keywords", "vectors", "estimate"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", choices=EMBEDDERS, default="granite-small")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--batch", type=int, default=32, help="passages embedded at once; fewer need less memory"
    )
    parser.add_argument("--sample", type=int, default=2000, help="passages to embed for estimate")
    args = parser.parse_args()
    if args.step == "passages":
        write_passages(args.data, args.workers)
    passages = Passages(args.data)
    if args.step == "passages":
        print(f"{len(passages):,} passages")
    elif args.step == "keywords":
        keywords.build(passages)
    elif args.step == "estimate":
        print(estimate(passages, Embedder(args.model, args.batch), args.sample))
    else:
        started = time.monotonic()
        for done in vectors.build(passages, args.model, Embedder(args.model, args.batch)):
            hours = (time.monotonic() - started) / 3600
            print(f"{done:,} of {len(passages):,} after {hours:.2f} hours", flush=True)


if __name__ == "__main__":
    main()
