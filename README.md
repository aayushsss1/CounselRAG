# CounselRAG

**Has the Supreme Court overruled this decision?**

CounselRAG is being rebuilt to answer that question with a small language model that runs on a laptop and a knowledge graph of Supreme Court citations. The benchmark behind it measures how much of the gap between a small model and a frontier model the graph can close, and whether the graph helps at all beyond a plain list of overruled cases.

> **Status: early rebuild.** The design is done. The data pipeline, graph, benchmark and demo are not built yet, and there are no results.

## Why this question

If a lawyer relies on a decision that a later case overruled, the argument can collapse. Text search struggles here, because the answer is not in the case itself. It is in a different opinion, written years later. That makes it a link to follow, which is what a graph is for.

## How it will work

```
opinions ──> citations ──> overruling links ──> graph ──┐
    │                                                   ├──> fixed tools ──> small model ──> answer + evidence
    └──────> passages ───> keyword + vector search ─────┘
```

Three choices matter most:

- **The benchmark's links come from the opinions.** An official table of overruled decisions is used to check the answers, never to build the graph being tested. The public demo is separate, and will use the official table until results are published.
- **The comparison is fair.** The small model with the graph will be tested against the same model with strong text search, and against a frontier model that gets the same graph.
- **Failure is allowed.** Success and failure are defined in advance, and the results will be published either way.

The full plan, including what would prove us wrong, is in [docs/DESIGN.md](docs/DESIGN.md).

## Progress

| Step | Status |
|---|---|
| Design, reviewed for engineering and methodology by AI agents | Done |
| Project skeleton and automated checks | Done |
| Supreme Court data pipeline | Next |
| Answer key and test questions | Planned |
| Citation and overruling extraction | Planned |
| Graph and tools | Planned |
| "Check a brief" demo, in the browser | Planned |
| Benchmark and results | Planned |

## Limits

- The first release will cover Supreme Court decisions through July 2020. It will not know about later overrulings, such as *Dobbs* overruling *Roe v. Wade*, except through a separate list of notices.
- It looks only for overruling by the Supreme Court. A decision can also lose force through a statute or a constitutional amendment.
- No lawyer has reviewed the labels.
- This is a research project, not legal advice.

## Development

Needs Python 3.12 or later.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## The original project

CounselRAG started as a course project that combined RAG over uploaded PDFs, a Wikipedia knowledge graph and a fine-tuned Gemma 2B. That version is kept at the tag [`v0-course-project`](https://github.com/aayushsss1/CounselRAG/tree/v0-course-project). It does not run as committed. The fine-tuning notebook also trained on questions without their answers, which is part of why this rebuild puts evaluation first.

## Licence

[MIT](LICENSE)
