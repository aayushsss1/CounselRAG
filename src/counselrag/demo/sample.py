"""Draw the opinions for ``tests/web/measure.mjs``: ``python -m counselrag.demo.sample OUT``.

Opinions of any type since 1880 with at least 3,000 characters, in an order that depends only on
their ids, so everyone with the same data gets the same ones.
"""

import argparse
import json
from pathlib import Path

import duckdb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--number", type=int, default=2000)
    args = parser.parse_args()
    rows = duckdb.execute(
        """select o.text, year(c.decided)
           from read_parquet($o) o join read_parquet($c) c using (scdb_id)
           where c.decided >= '1880-01-01' and length(o.text) >= 3000
           order by md5(o.opinion_id), o.opinion_id limit $n""",
        {
            "o": str(args.data / "clean" / "opinions.parquet"),
            "c": str(args.data / "clean" / "cases.parquet"),
            "n": args.number,
        },
    ).fetchall()
    lines = (json.dumps({"text": text, "year": year}, ensure_ascii=False) for text, year in rows)
    args.out.write_text("".join(f"{line}\n" for line in lines), "utf-8")
    print(f"{len(rows)} opinions, {args.out}")


if __name__ == "__main__":
    main()
