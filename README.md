# CounselRAG

**Has the Supreme Court overruled this decision?**

CounselRAG is being rebuilt to answer that question with a small language model that runs on a laptop and a knowledge graph of Supreme Court citations. The benchmark behind it measures how much of the gap between a small model and a frontier model the graph can close, and whether the graph helps at all beyond a plain list of overruled cases.

> **Status: early rebuild.** The design is done. The data pipeline, the citation graph and text search work. The overruling links, the benchmark and the demo are not finished, and there are no results yet.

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
| Supreme Court data pipeline | Done |
| Answer key: every label read by at least two AI readers, now with the owner for review | In progress |
| Test questions: templates written, waiting for the sealed answer key | In progress |
| Citations between decisions, found and matched | Done |
| Overruling extraction | Working. It names the right overruling decision for 53 of 88 development cases, and misses the target of 80%. [Why](docs/DESIGN.md#finding-overruling-links) |
| Graph database and lookup tools | Done |
| Text search, the baseline the graph has to beat | Keyword and vector search done, models not chosen yet |
| The loop in which a model answers questions with these tools, and the scoring | Working, tried on development cases only |
| ["Check a brief"](#check-a-brief), in the browser | Built, not online yet |
| Fine-tuned small model and a ready-made legal model, [to compare training with tools](docs/DESIGN.md#fine-tuned-models) | Planned |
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

### Building the data

1. Download the case list by hand from the Supreme Court Database: the [modern](https://scdb.la.psu.edu/data/2026-release-01/) and [legacy](https://scdb.la.psu.edu/data/scdb-legacy-07/) files, as CSV organized by Supreme Court citation. Save them as `data/raw/scdb_modern.zip` and `data/raw/scdb_legacy.zip`.
2. Run the pipeline:

   ```bash
   python -m counselrag.ingest
   ```

It checks those two files, downloads the opinions from [COLD Cases](https://huggingface.co/datasets/harvard-lil/cold-cases), and writes two tables to `data/clean`: 28,694 decisions and their opinions. Each opinion is marked as the Court's, a concurrence or a dissent, or as unclear when the text does not say (about 4% of opinions). It downloads about 32 GB, a few files at a time, and keeps about 550 MB.

The Supreme Court Database is free for non-commercial use. It is not covered by this project's licence, and none of its data is in this repository.

### Building the citation graph

```bash
python -m counselrag.graph.build
```

This finds the citations in every opinion, decides which decision each one means, and writes the links to `data/graph`. It takes several minutes. After a change to the matching rules, `--relink` repeats only the second half.

```bash
ollama pull qwen3.5:4b
python -m counselrag.graph.overrulings --without held_out.txt
```

This finds the sentences that say a decision was overruled. Rules read the clear ones, and a small model that runs on your computer with [Ollama](https://ollama.com) works out what "it" and "they" mean in the rest. It takes a few minutes and can be stopped and started again.

`held_out.txt` lists the decisions of the benchmark's test part, which the program must not read before the test. The list is published together with the results. Until then this step is only for the project itself, and the graph below can be built without it.

```bash
python -m counselrag.graph.store
```

This loads everything into a graph database, `data/graph/benchmark.lbug`, in under a second.

### Building text search

Keyword search needs two steps and no extra packages:

```bash
python -m counselrag.retrieve.build passages                 # seconds
python -m counselrag.retrieve.build keywords                 # about two minutes, 410 MB
python -m counselrag.retrieve.check_search --keywords-only   # tries it on questions made from the opinions
```

Vector search and reranking also need PyTorch and the models, which are large:

```bash
pip install -e ".[search]"
python -m counselrag.retrieve.build vectors --model granite-small   # over an hour; can stop and go on
```

Without `--keywords-only`, `check_search` compares keywords, vectors and reranking.

### Check a brief

Paste a legal text or open a PDF, and the page finds the U.S. Supreme Court citations in it. It shows which decisions were overruled, with the source, and which citations match no decision, as happens with ones made up by a chatbot. It runs in the browser without a language model, and the text is never sent anywhere.

```bash
pip install -e ".[evals]"
python -m counselrag.demo.build        # writes web/data; needs the data from "Building the data"
python -m http.server -d web           # then open http://localhost:8000
node --test tests/web/check.test.js    # tests of the checking logic
```

How well it works is measured in [the design](docs/DESIGN.md#demo). `web/data/overruled.json` lists answers of the benchmark, so don't open it if you want to be tested.

### Asking a model

With [Ollama](https://ollama.com) running and a model in it, such as `ollama pull qwen3.5:4b`, this answers a file of questions with the graph tools, and then scores the answers:

```bash
pip install -e ".[search]"
python -m counselrag.evals.run --questions QUESTIONS.jsonl --condition graph --model qwen3.5:4b
python -m counselrag.evals.report --questions QUESTIONS.jsonl data/runs/*.jsonl
```

Other conditions are `closed`, `single`, `text`, `list`, `citations` and `lookup`, explained in [the design](docs/DESIGN.md#conditions). Given several runs, the report also compares them. The question files are written once the answer key is sealed.

### Building the benchmark

`pip install -e ".[evals]"` adds a PDF reader. Then `python -m counselrag.evals.build STEP --key FOLDER` runs one step at a time, from reading the official table of overruled cases to sealing the answer key. The steps are listed at the top of [`build.py`](src/counselrag/evals/build.py). `FOLDER` must be outside the repository, because it holds the test answers. `python -m counselrag.evals.questions --key FOLDER` then writes the questions.

The commands print totals only. If you want to be tested, don't open that folder.

## The original project

CounselRAG started as a course project that combined RAG over uploaded PDFs, a Wikipedia knowledge graph and a fine-tuned Gemma 2B. That version is kept at the tag [`v0-course-project`](https://github.com/aayushsss1/CounselRAG/tree/v0-course-project). It does not run as committed. The fine-tuning notebook also trained on questions without their answers, which is part of why this rebuild puts evaluation first.

## Licence

[MIT](LICENSE)
