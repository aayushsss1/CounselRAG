# CounselRAG design

Status: proposed, 2026-12-24. Nothing described here is built yet unless a section says so.

## The question

**How much of the gap between a small local model and a frontier model can a legal knowledge graph close, and on which kinds of questions?**

The product built around that question answers a narrower one that matters to anyone citing a case: *is this Supreme Court decision still good law?*

## Why this project

CounselRAG began as a course project with a good idea: keep the language model small and put the knowledge in a graph. The original code did not test that idea. The fine-tuning notebook trained on questions without their answers, the graph came from the openings of Wikipedia articles, and the evaluation was three questions.

The rebuild has three audiences:

1. **Hiring managers for AI engineer and data or knowledge graph engineer roles**, who should understand it in two minutes and find real engineering underneath.
2. **Visitors**, who should be able to try it without installing anything.
3. **Reviewers of a possible poster or workshop paper**, who will look for unfair comparisons.

## What prior work says

- A small model with a domain graph can match a much larger model that has **no** retrieval. With the same graph, the larger model usually stays ahead. In one legal study the scores were 51.3 (8B with graph), 41.9 (large, no retrieval) and 58.7 (large, same graph), computed as unweighted category means from [LegalGraphRAG](https://aclanthology.org/2026.acl-long.1738/).
- Graphs help on multi-hop and temporal questions. They do little for single-fact lookups and can hurt when the right answer is to decline ([RAG vs GraphRAG](https://arxiv.org/abs/2502.11371)).
- Finding the overruled case in a full opinion is hard for large models: 71.19% for GPT-5 and 2.12% for Qwen3-235B ([Zhang et al.](https://arxiv.org/abs/2510.20941)).
- We found no US benchmark that tests precedent validity properly. In [CAR](https://github.com/andremir/car-retrieval), for example, all 122 cases are overruled, so always answering "no" scores 100%.

The literature search was limited. It must be repeated before any claim of novelty.

## Hypotheses

Written before any results exist. The confirmatory tests are fixed when the plan is registered, before the test set is run.

| | Hypothesis | What would prove it wrong |
|---|---|---|
| **H1** | On validity questions, a small model with graph and text beats the same model with the best text-only retrieval. | The difference is not above zero after correction. |
| **H2** | On the broad set, small model + graph + text is no more than 5 points behind a frontier model with the best text-only retrieval. | The 95% interval for the difference reaches below -5 points. |
| **H3** (exploratory) | The graph helps the small model more than it helps the frontier model. | The interaction is zero or negative. |

We expect little or no gain on single-fact questions and a possible loss on questions that should be declined. Those results are reported whatever they show.

**We will not claim** that a small model "matches" or "beats" a frontier model on the strength of a comparison where only the small model had retrieval.

## Goals, non-goals and things that would make this a failure

**Goals**
- A Supreme Court citation and overruling graph, rebuildable with one command, with provenance on every edge and measured extraction accuracy.
- A public test set for precedent validity that cannot be passed by always giving the same answer.
- A benchmark in which every model gets the same evidence, tools and token budget.
- A public demo that runs a small model.

**Non-goals for the first release**
- Legal advice, state law, lower federal courts, or full coverage of statutes.
- "Followed", "distinguished" or "criticised" labels. No open labels of usable quality exist at scale.
- Reinforcement learning. It is expensive and unstable, and supervised tuning gives most of the gain in published work.

**Failure even if everything runs**
- The graph's answers and the test's answers come from the same table.
- The demo says an overruled case is good law without showing its cutoff date.
- A headline number that a careful reader can explain by an unfair baseline.

## Approaches considered

| Approach | For | Against |
|---|---|---|
| A. Polish the existing app: chat with your PDFs plus a Wikipedia graph | Fastest | Looks like many other projects. Wikipedia adds little that models have not memorised. No measurable claim. |
| **B. Measurement study plus a good-law assistant (chosen)** | Shows data engineering, graph engineering and evaluation. Useful whichever way the result goes. Can become a poster. | More work before there is something to see. Rests on extracting overruling links accurately. |
| C. Train a small model with reinforcement learning to walk the graph | Impressive to specialists | Needs rented GPUs, can collapse in training, and hides the graph work that the target roles care about. |

B leaves room for C later, because the same tools and test set can be reused.

## Architecture

```
 COLD Cases (CC0)         SCDB (non-commercial)
        |                        |
        v                        v
   1. ingest  ---------->  2. match and clean
                                 |
                                 v
                    3. extract and resolve citations
                                 |
                    4. detect overruling in opinion text
                                 |
             +-------------------+--------------------+
             v                                        v
   5a. passage index                        5b. property graph
   (BM25 + vectors + reranker)              (cases, opinions, edges)
             |                                        |
             +-------------------+--------------------+
                                 v
                  6. typed tools (same for every model)
                                 |
                                 v
                 7. agent loop: small or frontier model
                                 |
                                 v
              8. structured answer + citation check
                   |                          |
                   v                          v
               9. demo                 10. benchmark  <--- answer key
                                                      (never enters 1-8)
```

### Data

| Source | Use | Access and licence |
|---|---|---|
| [COLD Cases](https://huggingface.co/datasets/harvard-lil/cold-cases) | Opinions and metadata | CC0, open download. Pinned to revision `5d8d0d8457ef63b6463af9737da21d3badd924ad`. |
| [Supreme Court Database](https://scdb.la.psu.edu/data/) (SCDB) | Identify real decisions; case metadata; flag for altered precedent | Treated as CC BY-NC. Fetched by script, never committed. |
| [Constitution Annotated](https://www.govinfo.gov/content/pkg/GPO-CONAN-2022/pdf/GPO-CONAN-2022-42.pdf) table of overruled decisions | **Answer key only** | Rights statement to be confirmed before a derived file is published. |
| [CourtListener](https://www.courtlistener.com/help/api/bulk-data/) | Decisions after the first release's cutoff | Free, token needed for the API. Later phase. |

What we measured in COLD Cases on 2026-12-24, using only its small columns:

- 498,975 rows belong to the Supreme Court. Most are one-line orders.
- 31,242 rows have a U.S. Reports citation and are cited at least once. **This is not a usable filter by itself:** U.S. citations almost disappear after 2014, while Supreme Court Reporter (`S. Ct.`) citations continue to 2020. Matching to SCDB must accept either form.
- Coverage is effectively nothing after mid-2020. *Dobbs* (2022) did not turn up.
- Supreme Court rows are spread over every file, so ingest streams about 29 GB once and keeps an estimated 1 GB. The full stream has not been run yet.

We do not use the Caselaw Access Project website, because its `robots.txt` disallows automated access.

**Cutoff.** The first release covers decisions through the end of the October 2019 term (July 2020). Every answer, page and dataset card states that date. Overrulings after it are left out of the test set.

### Graph schema

| Node | Key fields |
|---|---|
| `Case` | id, name, U.S. and S. Ct. citations, date decided |
| `Opinion` | case, type (majority, plurality, concurrence, dissent), author |
| `Passage` | opinion, character offsets, text |
| `Provision` | constitutional clause or U.S. Code section |

| Edge | Meaning |
|---|---|
| `CITES` (Opinion to Case) | One per cited case, with count and the passages involved |
| `OVERRULES` (Case to Case) | Scope (whole or part), evidence passage, confidence |
| `DESCRIBED_AS_OVERRULED` (Opinion to Case) | A later opinion says the case was overruled. A second, separate signal. |
| `INTERPRETS` (Opinion to Provision) | From statutory and constitutional citations in the text |

Every edge records its source, the extractor version and the text span that supports it. `CITES` starts at an opinion and not at a case, because a dissent citing a case is not the Court relying on it.

### Finding overruling links without copying the answers

1. Find overruling language in majority and plurality opinions.
2. Link it to a citation in the same or a neighbouring sentence.
3. Classify the sentence: does *this* Court overrule *that* case, now? This must reject "we decline to overrule", "respondent asks us to overrule" and descriptions of past overrulings.
4. Require the overruled case to be older.
5. Record scope and evidence.

SCDB's altered-precedent flag audits for misses, since it names the overruling case but not the overruled one. The Constitution Annotated table is used only to score the result.

A separate graph built from the official table is reported as an **upper bound**, clearly labelled, and is never the main system.

### Storage

Parquet files are the source of truth. The graph loads into [LadybugDB](https://github.com/LadybugDB/ladybug), the MIT-licensed fork of the archived Kuzu project, which runs inside the application and speaks Cypher. In a trial load, 28,090 cases and 284,940 edges took 12 MB, and a two-hop query took 10 ms. The fork is young, so all access goes through one small interface that could be backed by DuckDB instead.

### Retrieval

BM25 and vector search, merged by reciprocal rank fusion, then a cross-encoder reranker. This is also the strongest text-only baseline, so it gets the same care as the graph. The graph adds two things on top: it can bring in passages that search missed, and it attaches a note such as "overruled by X on date Y" to any passage from an affected case.

### Tools

Small models write unreliable graph queries, so every model gets the same five fixed operations. Each accepts several cases at once and returns at most 20 ranked results plus a total count.

| Tool | Purpose |
|---|---|
| `find_case(name_or_citation)` | Resolve a name or citation to a case |
| `search_passages(query, case_ids?, before?)` | Hybrid text search |
| `case_status(case_ids, as_of?)` | Overruling links with date, scope and evidence |
| `citing_cases(case_ids, opinion_type?, after?, before?)` | Who cites this |
| `cited_cases(case_ids, opinion_type?)` | What this cites |

In text-only conditions, `case_status`, `citing_cases` and `cited_cases` are removed and passage notes are switched off. Nothing else changes.

### Answers

The model returns a fixed structure: status (`good_law`, `overruled`, `overruled_in_part`, `cannot_determine`), the overruling case and year where relevant, supporting citations, and a short explanation. A deterministic check then confirms that every cited case exists and was actually retrieved.

`cannot_determine` is a real answer. The absence of an overruling link is shown to users as "no overruling found in decisions through July 2020", not as proof that a case is good law.

### Models

Small candidates are Granite 4.2 3B and 8B, Qwen3-4B and Qwen3.5 4B. All are Apache-2.0. The final two are chosen on development questions and not on vendor scores. The comparison also includes one larger open model and Claude Opus 5.6 as the frontier model. The original fine-tuned Gemma 2B is run on the development set as a historical baseline.

**Training data never contains Claude output.** Anthropic's [usage policy](https://www.anthropic.com/legal/aup) prohibits using outputs to train a model without prior authorization. If fine-tuning happens, correct tool paths come from running queries on the graph, and any reasoning text comes from an openly licensed model. Claude may write code, review it, help draft test questions and act as the frontier baseline.

## Benchmark

### Test sets

| Set | Size | Purpose |
|---|---|---|
| **Good-law set** (new) | About 480 at most | H1. Overruled cases paired with controls that are still good law. |
| **Broad set** (new) | About 1,250, one per case, including the good-law set | H2. Adds direction, chains, counting, as-of-date, single-fact and unanswerable questions. |
| [Bar Exam QA](https://huggingface.co/datasets/reglab/barexam_qa) | 1,195 | Does the graph help general legal reasoning? We expect not. |
| [LegalBench](https://arxiv.org/abs/2308.11462) SCALR | 571 | Inexpensive outside check on Supreme Court reasoning. |

The official table lists 280 distinct overruled cases before the cutoff is applied. About 40 are reserved for development.

**Controls** are matched on decade, citation count and issue area, and include cases that were criticised but survived. A case missing from the official table is not proven to be good law, so controls also need an independent check, and a sample goes to someone with legal training.

**Question wording** includes descriptions of a doctrine that do not name the case, because keyword search nearly solves questions that do.

### Rules against fooling ourselves

1. **Any field used as an answer is excluded from the graph build.** The answer key lives in its own directory. An automated test fails if code outside the evaluation package reads it.
2. **Splits are by case**, fixed before any tuning. No test case appears in training or prompt examples.
3. **The test set is run once** for the confirmatory tests, after the plan is registered.
4. **Every model gets every main condition** with the same corpus, prompts and token budget.

### Conditions

Closed-book; BM25; hybrid with reranker; agentic text search (on a subset); graph only; graph and text; gold evidence; gold evidence with one item removed.

### Ablations

Fixed context budget; randomly rewired edges; 5%, 10% and 20% of edges deleted; a weaker and a stronger embedding model.

### Memorisation

Famous cases are in every model's training data. We report closed-book scores for every question, split results by how often a case is cited, and build a renamed copy of 300 to 400 items in which parties, citations and dates are changed in both the text and the graph.

### Scoring and statistics

- The main score is exact match on status, case and year, with set F1 for lists. No AI judge is involved in it.
- Correct, wrong and declined rates are reported separately.
- Paired comparisons use McNemar's test and bootstrap intervals, with Holm's correction for the confirmatory tests.
- At 30% disagreement between systems and 80% power, detecting 5 points needs about 940 questions and 10 points about 234. The good-law set can therefore detect about 7 points. The real disagreement rate comes from the development set, and sizes are updated before registration.
- Cost per correct answer, median and 95th-percentile latency, and the cost of building the graph are all reported.

## Checkpoints

The thresholds are judgement calls, set now so they cannot move later.

| | Question | Continue if | Otherwise |
|---|---|---|---|
| **1** | Can overruling links be extracted from text? | Precision at least 0.90 and recall at least 0.80 on held-out pairs | Publish the extraction study as the main result, and use the official-table graph only as a labelled upper bound |
| **2** | Can the small model use correct evidence? | Within 15 points of the frontier model when both get gold evidence | Fine-tune, or change the model, before adding more graph features |
| **3** | Is the frontier run affordable? | A 20-question pilot projects a total the owner approves | Reduce conditions before reducing questions |

Fine-tuning starts only after checkpoint 2 and only if untuned results leave room for it.

## Demo

- **Ask about a case.** Shows the status, the passage that proves it, the path through the graph and the data cutoff.
- **Check a brief.** Paste text or upload a PDF. Every Supreme Court citation in it is found and checked. Files are processed in memory and not stored. This keeps the original project's PDF feature and gives it a clear job.
- **Compare.** Browse benchmark questions and see how each model answered with and without the graph. These answers are precomputed, so visitors cannot spend API money.

The comparison pages are a static site. The live small model runs on a free hosted GPU space if limits allow, with recorded examples as a fallback.

## Engineering

- Python 3.12 package under `src/counselrag/` with `ingest`, `graph`, `retrieve`, `agent`, `evals` and `demo` modules.
- Tests run in GitHub Actions on a small committed fixture corpus. No test needs the full data or an API key.
- Secrets come from a git-ignored `.env`. The benchmark runner has a hard spending cap and caches every response.
- Each run saves the code version, data revision, prompts, model identifiers and raw outputs.
- The original code is kept under the tag `v0-course-project`.

## Delivery

Each step is one pull request, reviewed separately for engineering and, where it touches evaluation, for methodology.

1. This design.
2. Project skeleton, automated checks, honest README, tag for the original code.
3. Ingest and SCDB matching.
4. Citation extraction and resolution, scored on about 200 checked citations.
5. Overruling extraction, scored against the answer key. **Checkpoint 1.**
6. Graph store and typed tools.
7. Text retrieval baselines.
8. Test sets and benchmark harness. **Checkpoint 2.**
9. Small-model agent and development results.
10. Frontier runs. **Checkpoint 3.**
11. Fine-tuning, if justified.
12. Demo.
13. Results, dataset card and poster draft.

The [CS&Law 2027 poster](https://computersciencelaw.org/2027-cfp/) deadline is 9 February 2027. It accepts work in progress, so steps 1 to 8 would be enough for an honest submission.

## Decisions for the owner

- **Licence.** The repository has none, so others may not legally reuse it. Proposed: MIT for code, CC BY 4.0 for the new test set.
- **API budget** for frontier runs. The rough estimate is $600 for the full design, to be replaced by the pilot's measurement.
- **Legal review.** A few paid hours from a lawyer or advanced law student, on about 100 items, would do more for credibility than any other spending.
- **Registration.** Publishing the plan on OSF needs the owner's account.
