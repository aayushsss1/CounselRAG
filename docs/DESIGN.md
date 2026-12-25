# CounselRAG design

Status: version 2, 2026-12-24, revised after an engineering review and a methodology review. Nothing described here is built yet unless a section says so.

## The question

**How much of the gap between a small local model and a frontier model can a legal knowledge graph close, and on which kinds of questions?**

We test it on a question with a checkable answer: *has the Supreme Court overruled this decision?*

We avoid the phrase "good law" for our own results. Lawyers use it more broadly than we can support. A decision can also lose force through a statute, a constitutional amendment, or later cases that never say "overruled".

## Why this project

CounselRAG began as a course project with a good idea: keep the language model small and put the knowledge in a graph. The original code did not test that idea. The fine-tuning notebook trained on questions without their answers, the graph came from the openings of Wikipedia articles, and the evaluation was three questions.

The rebuild has three audiences:

1. **Hiring managers for AI engineer and data or knowledge graph engineer roles**, who should understand it in two minutes and find real engineering underneath.
2. **Visitors**, who should be able to try it without installing anything.
3. **Reviewers of a possible poster or workshop paper**, who will look for unfair comparisons.

## What prior work says

- A small model with a domain graph can match a much larger model that has **no** retrieval. With the same graph, the larger model usually stays ahead. On Chinese criminal charge prediction the scores were 51.3 (8B with graph), 41.9 (large, no retrieval), 50.1 (large, plain retrieval) and 58.7 (large, same graph). These are unweighted category means computed from [LegalGraphRAG](https://aclanthology.org/2026.acl-long.1738/).
- Graphs help on multi-hop and temporal questions. They do little for single-fact lookups and can hurt when the right answer is to decline ([RAG vs GraphRAG](https://arxiv.org/abs/2502.11371)).
- We found no US benchmark that tests overruling properly. In [CAR](https://github.com/andremir/car-retrieval), for example, all 122 cases are overruled, so always answering "no longer good law" scores 100%.

The literature search was limited. It must be repeated before any claim of novelty.

## Hypotheses

Written before any results exist, and fixed when the plan is registered.

**H1, the one confirmatory test.** On the overruling test set, a small model with text and graph tools scores higher than the same model with agentic text search. Both get the same loop, limits and instruction to check for later overruling. Tested at the 5% level.

- *Supported:* the 95% interval for the difference lies wholly above zero.
- *Contradicted:* it lies wholly below zero.
- *Otherwise:* inconclusive, and reported that way.

**H1 alone does not show that a graph is needed.** One tool returns overruling records directly, so a plain list might do as well. Three planned comparisons deal with that:

| Comparison | What it tells us |
|---|---|
| Graph vs **flat list** (the same extracted records, no citation tools) | Whether graph structure adds anything beyond the records |
| Graph without overruling records vs text search | Whether citation links alone help |
| **Lookup with no model** | What the language model adds |

If the graph does not beat the flat list, we attribute the gain to the extracted overruling records and not to graph structure.

**Exploratory: the size of the gap.** We report raw scores for the small and frontier models with text and with the graph, always all four together. Share of gap closed is

`(small+graph - small+text) / (frontier+text - small+text)`

It is reported with its interval, and only when the starting gap is at least 10 points, because the ratio is unstable below that. We make no claim that the small model is "as good as" the frontier model. Showing that within 5 points would need about 940 to 2,600 questions, more than this design has.

We expect little or no gain on single-fact questions and a possible loss on questions that should be declined. Those results are reported whatever they show.

## Goals, non-goals and things that would make this a failure

**Goals**
- A Supreme Court citation and overruling graph, rebuildable with one command, with provenance on every edge and measured extraction accuracy.
- A public overruling test set that cannot be passed by always giving the same answer or by using case metadata alone.
- A benchmark in which every model is offered the same evidence, tools and retrieval budget.
- A public demo that people can use in under a minute.

**Non-goals for the first release**
- Legal advice, state law, lower federal courts, or full coverage of statutes.
- "Followed", "distinguished" or "criticised" labels. We found no open labels of usable quality at scale.
- Reinforcement learning. It is expensive and unstable, and supervised tuning gives most of the gain in published work.
- General legal benchmarks such as Bar Exam QA. They can be added later.

**Failure even if everything runs**
- The graph's answers and the test's answers come from the same source.
- The demo tells someone that *Roe v. Wade* still stands.
- A headline number that a careful reader can explain by an unfair baseline.

## Approaches considered

| Approach | For | Against |
|---|---|---|
| A. Polish the existing app: chat with your PDFs plus a Wikipedia graph | Fastest | Looks like many other projects. Wikipedia adds little that models have not memorised. No measurable claim. |
| **B. Measurement study plus an overruling checker (chosen)** | Shows data engineering, graph engineering and evaluation. Useful whichever way the result goes. Can become a poster. | More work before there is something to see. Rests on extracting overruling links accurately. |
| C. Train a small model with reinforcement learning to walk the graph | Impressive to specialists | Needs rented GPUs, can collapse in training, and hides the graph work that the target roles care about. |

B leaves room for C later, because the same tools and test set can be reused.

## Architecture

```
 COLD Cases (CC0)       SCDB (non-commercial)
        |                      |
        v                      v
   1. ingest  -------->  2. match cases, choose opinion text
                               |
                               v
                  3. extract and resolve citations
                               |
                  4. detect overruling in opinion text
                               |
             +-----------------+------------------+
             v                                    v
   5a. passage index                    5b. property graph
             |                                    |
             +-----------------+------------------+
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
             9. demo                 10. benchmark  <--- sealed answer key
                                                    (never enters 1-8)
```

### Data

| Source | Use | Access and licence |
|---|---|---|
| [COLD Cases](https://huggingface.co/datasets/harvard-lil/cold-cases) | Opinions and metadata | CC0, open download. Pinned to revision `5d8d0d8457ef63b6463af9737da21d3badd924ad`. |
| [Supreme Court Database](https://scdb.la.psu.edu/data/) (SCDB) | Build: identify real decisions, plurality status, presence of dissents. Evaluation: dispositions and the altered-precedent flag. | Treated as CC BY-NC. Fetched by script, never committed. The older file is read as cp1252, not UTF-8. |
| [Constitution Annotated](https://www.govinfo.gov/content/pkg/GPO-CONAN-2022/pdf/GPO-CONAN-2022-42.pdf) table of overruled decisions | **Starting point for the answer key only** | Rights statement to be confirmed before a derived file is published. |
| [CourtListener](https://www.courtlistener.com/help/api/bulk-data/) | Decisions after the cutoff | Free, token needed for the API. Later phase. |

We do not use the Caselaw Access Project website, because its `robots.txt` disallows automated access.

**Measured on 2026-12-24**
- COLD Cases has 498,975 Supreme Court rows. Most are one-line orders.
- 28,731 of 28,893 SCDB cases decided through July 2020 (99.4%) match a row by U.S. or `S. Ct.` citation. Both forms are needed: U.S. citations alone match only 48.8% for 2010 to 2019.
- About 90% match exactly one row. Party name, date and "has citations" settle most of the rest and leave 711 cases that need a rule or a manual look.
- Coverage is effectively nothing after mid-2020.

**Ingest.** Download one of the 32 files, keep the matching Supreme Court rows, delete it, move on. One file took 17 seconds to download and 2 seconds to filter, at 2.2 GB peak memory. The whole run should take about 11 minutes, need about 1.2 GB of temporary space and keep about 0.5 GB. The full run has not been done yet.

**Cutoff.** The first release covers decisions through the October 2019 term (July 2020). Every question, answer, page and dataset card says so.

### Which opinion text to use

Most cases (74%) have one combined text and nothing else. When separate opinions exist, the combined text is nearly always there too, so loading everything would count citations twice. Of the cases that had dissenting votes, 31% have only one text.

1. If separate opinions exist, use them and ignore the combined text.
2. Otherwise use the combined text with type `combined_unsplit`. Mark it when SCDB records dissenting votes.
3. Remove the syllabus, which is not part of the opinion.
4. Split modern combined texts at running headers such as "THOMAS, J., dissenting" where they exist.
5. Take plurality status from SCDB, because the dataset almost never labels it.
6. When the type is unknown, tools say "opinion type unknown". They never guess.

Character offsets always refer to the cleaned text we store, which is saved with a version number.

### Graph schema

| Node | Key fields |
|---|---|
| `CaseNode` | stable id, name, all known citations, date decided |
| `Opinion` | type (majority, plurality, concurrence, dissent, `combined_unsplit`), author |
| `Passage` | character offsets, text |
| `Provision` | constitutional clause or U.S. Code section |

| Edge | Meaning |
|---|---|
| `HAS_OPINION`, `HAS_PASSAGE` | Structure |
| `CITES` (Opinion to CaseNode) | One per cited case, with count and passages |
| `OVERRULES` (CaseNode to CaseNode) | Scope (whole, part, unclear), evidence passage, which signals support it, confidence |
| `DESCRIBED_AS_OVERRULED` (Opinion to CaseNode) | A later opinion says the case was overruled. Stores the overruling case when named. |
| `INTERPRETS` (Opinion to Provision) | From statutory and constitutional citations |

Every edge records its source, the extractor version and the supporting text. `CITES` starts at an opinion because a dissent citing a case is not the Court relying on it. The node is `CaseNode` because `Case` is a reserved word in the database.

### Resolving citations

A number lookup is not enough. In a sample of opinions since 2010, 44% of full U.S. citations had blank page numbers ("576 U. S. ___"). Before 1875, 72 of 155 citations to early named reporters ("6 Wheat. 204") found no match. The resolver therefore also uses case name plus year, and a table that converts early reporters to U.S. volumes. Accuracy is measured on about 200 citations spread across eras and checked by hand, and we report who checked them.

### Finding overruling links

A first test on 42 known pairs showed how much the wording varies:

| Search rule, within 600 characters | Pairs reachable |
|---|---|
| "overrul-" near a citation | 12 of 42 (29%) |
| "overrul-" near a citation or the case name | 22 of 42 (52%) |
| Wider wording near either | 34 of 42 (81%) |

These are ceilings on what a classifier could then find. The method is:

1. Find candidate passages in the Court's opinion using wide wording ("overrule", "disapprove", "no longer controlling", "reject" and similar) near a case name or a citation.
2. Classify a full paragraph: does *this* Court overrule *that* case, now? Reject "we decline to overrule", "respondent asks us to overrule" and descriptions of past overrulings.
3. Separately collect later descriptions such as "*X*, overruled by *Y*". **This is a main input, not a cross-check**, because later opinions often state plainly what the original left implicit.
4. Merge the two signals, keep both sources of evidence, and require the overruled case to be older.

SCDB's altered-precedent flag is **not** used here. It marks nearly every overruling decision in the answer key, so using it would hand the extractor most of the answer.

### Two graphs, kept apart

| | Benchmark graph | Product graph |
|---|---|---|
| Overruling links | Extracted from opinion text only | Extracted links, plus the published answer key, plus a short hand-made list of notices |
| Notices | None | Overrulings after July 2020 and well-known displacement by amendment or statute |
| Used in | Every reported score | The public demo |

Every link in the product graph shows which source it came from.

### Storage

Parquet files are the source of truth. The graph loads into [LadybugDB](https://github.com/LadybugDB/ladybug) 0.24.1, pinned: the MIT-licensed fork of the archived Kuzu project, which runs inside the application and speaks Cypher. In a trial with synthetic data of this shape (29,000 cases, 58,000 opinions, 300,000 citations) it loaded in 0.7 seconds and took 15.6 MB. The fork is young, so all access goes through one small interface that DuckDB could back instead.

### Retrieval

BM25 and vector search, merged by reciprocal rank fusion, then a cross-encoder reranker. Passages follow paragraph breaks, with a target of about 300 tokens. The embedding model and reranker are chosen in step 9 from open-weight models that run on the laptop, by recall at 10 on development questions, and then frozen. This is also the core of the text-only baseline, so it gets the same care as the graph.

### Tools

Small models write unreliable graph queries, so every model gets the same fixed operations. Each accepts several cases at once and returns at most 20 ranked results plus a total count.

| Tool | Text search | Flat list | Citations only | Full graph |
|---|---|---|---|---|
| `find_case(name_or_citation)`: up to five candidates with name, citation and year | yes | yes | yes | yes |
| `search_passages(query, case_ids?, before?)` | yes | yes | yes | yes |
| `overruling_records(case_ids, as_of?)`: links with date, scope and evidence | | yes | | yes |
| `citing_cases(case_ids, opinion_type?, after?, before?)` | | | yes | yes |
| `cited_cases(case_ids, opinion_type?)` | | | yes | yes |

Notes such as "overruled by X on date Y" appear on passages only in the full graph condition.

**Limits, equal for all models:** six tool calls and 6,000 tokens of retrieved text per question. Reasoning tokens are not capped equally, because models use them differently. They are measured and reported.

### Answers

The model returns a fixed structure: status, the overruling case and year where relevant, supporting citations and a short explanation. Status is one of `overruled`, `overruled_in_part`, `no_overruling_found` or `cannot_determine`. A deterministic check then confirms that every cited case exists and was actually retrieved.

### Models

- **Small candidates:** Granite 4.2 3B and 8B, Qwen3-4B and Qwen3.5 4B, all Apache-2.0. **One is named as the primary model before registration**, chosen on development questions. A second is exploratory.
- **Frontier:** Claude Opus 5.6, with the effort level reported and a small effort sweep on development questions.
- **Historical baseline:** the original fine-tuned Gemma 2B, on development questions only.
- **Tuning effort:** each model gets the same number of rounds of prompt adjustment on development questions, and the rounds are logged.

**Training data never contains Claude output.** Anthropic's [usage policy](https://www.anthropic.com/legal/aup) prohibits using outputs to train a model without prior authorization. If fine-tuning happens, correct tool paths come from running queries on the graph, and any reasoning text comes from an openly licensed model.

**Claude does not write test questions**, because it is one of the systems being tested. Questions come from templates. Doctrine descriptions come from a person or an open model that is not in the comparison.

## Benchmark

### Test sets

| Question type | Items | Where the answer comes from | Why it is independent of the graph |
|---|---|---|---|
| **Overruling: status, by which case, what year** (H1) | About 400: 200 overruled, 200 controls | Corrected answer key | Benchmark graph links come only from opinion text |
| Status as of an earlier date | About 100, analysed separately | Answer key dates | As above. These reuse H1 cases, so they never count as extra H1 items |
| Single fact: how the Court disposed of the case | About 100 | SCDB disposition | Disposition is not loaded into the graph |
| False premise and unanswerable | About 100 | Written so that the correct answer is known by construction | No edge holds the answer |

We dropped counting questions, because the graph's own totals would be the answer. Chains of overrulings are too rare to test (five or six cases), so they become worked examples.

### The answer key

The official table is a starting point and not the truth. By its own account it does not necessarily reflect the current state of the law. We confirmed two kinds of problem in it:

- **Missing entries.** *Austin v. Michigan Chamber of Commerce* is absent, although *Citizens United* overruled it.
- **Surprising entries.** *Plessy v. Ferguson* is listed as overruled by a 1983 case and not by *Brown*.

So we publish a corrected key in which every change has a quotation and a reason. If more than one decision overruled a case, any of them is accepted. The table lists 276 distinct overruled cases before the cutoff.

**Controls** are decisions for which we found no Supreme Court overruling through July 2020. A candidate is excluded if SCDB, later opinions, a statute or an amendment raises a doubt, or if it was overruled after the cutoff. Controls are matched to overruled cases on decade, issue area, whether anyone dissented, and citations received *before the overruling date*. Cases that were criticised but survived form a separate, individually reviewed group.

**Labels need legal review.** The aim is for two legally trained readers to check every control and every partial overruling. If that is not possible, the dataset card and every result say the labels were not reviewed by lawyers.

### Splits and sealing

- Splits are by *group*: all cases linked through a shared overruling decision stay together. The 276 cases form 222 groups.
- About 60 groups go to development. They include all 40 cases the engineering reviewer sampled and every case named in this document or its reviews.
- The key is built **before** extraction work starts. The test part is stored outside the repository, its SHA-256 hash is committed, and whoever writes the extractor does not have it.
- The test part is used once, after registration, to score both extraction and the models. It is published with the results.

### Rules against fooling ourselves

1. **No answer may come from the same source or extraction step as the graph edge that would answer it.** Shared identifiers, names and dates are allowed and are listed in the dataset card.
2. **Controls are never screened using the graph's own output.**
3. **A classifier that sees only metadata must score near 50%** on the overruling set. Its score is published.
4. **Every model gets every main condition** with the same corpus, tools and limits.
5. Every question states "as of July 2020", since frontier models know later law.
6. Every change to a threshold, prompt or label after this version is logged.

### Conditions

| Condition | Overruling set | Other questions |
|---|---|---|
| Closed-book | yes | yes |
| Single-shot hybrid retrieval | yes | yes |
| Agentic text search (**H1 baseline**) | yes | yes |
| Flat list | yes | |
| Citations only | yes | |
| Full graph (**H1 system**) | yes | yes |
| Gold evidence | yes | |
| Gold evidence with a key item removed | yes | |
| Lookup with no model | yes, no model runs | |

That is about 4,400 runs per model. On this laptop, one call with a prompt of about 4,500 tokens took 11 to 13 seconds, so a small model needs roughly 15 hours for single calls and up to about two days with tool use.

**Ablations** use the primary small model on the overruling set only: randomly rewired edges, and 10% of edges deleted.

**Memorisation.** We report closed-book scores for every question, split results by how often a case is cited, and test a renamed copy of about 300 items in which parties, citations and dates are changed in both the text and the graph.

### Scoring and statistics

- The main score is exact match on status, overruling case and year. No AI judge is involved.
- Correct, wrong and declined rates are reported separately.
- H1 uses McNemar's test on the same questions, with a bootstrap interval that resamples groups.
- With 400 items and 80% power, H1 can detect a difference of about 8 points if the systems disagree on 30% of questions, and about 9 points at 40%. The real disagreement rate comes from development data.
- Cost per correct answer, median and 95th-percentile latency, and the cost of building the graph are all reported.

## Checkpoints

The thresholds are judgement calls, set now. Decisions use the point estimate, and the interval is always published beside it. Each checkpoint allows at most three attempts, and all attempts are reported.

| | Question | Measured on | Continue if | Otherwise |
|---|---|---|---|---|
| **1** | Can overruling links be extracted from text? | About 75 development cases (recall interval about ±9 points) | Recall at least 0.80. Precision at least 0.90, where every link missing from the key is judged by hand by someone who does not know which system produced it. | Publish the extraction study as the main result, and run the model comparison only with a clearly labelled upper-bound graph |
| **2** | Is the frontier run affordable? | A 20-question pilot | The projected total is approved by the owner | Cut conditions before questions |
| **3** | Can the small model use correct evidence? | About 150 development items (interval about ±9 points) | Within 15 points of the frontier model when both get gold evidence | Fine-tune or change the model before adding graph features |

**Checkpoint 1 may well fail.** Simple rules reach 81% of pairs at best before any classifier. The fallback is a real plan and still a useful result.

## Demo

- **Check a brief.** Paste text or upload a PDF, and every Supreme Court citation in it is found and checked. It needs no language model, so it can launch early and stay free. Uploaded files are deleted after processing. This gives the original project's PDF feature a clear job.
- **Ask about a case.** Shows the status, the passage that proves it, the path through the graph and the cutoff.
- **Compare.** Browse benchmark questions and see how each model answered in each condition. These answers are precomputed, so visitors cannot spend API money.

**Every "overruled" flag shows its evidence.** Overruled cases are only about 1% of decisions. Even a checker that is right 95% of the time on both kinds of case would have only about 16% of its flags correct at that rate.

"Compare" is a static site. The live parts run on a Hugging Face ZeroGPU Space, which supports Gradio only and gives signed-out visitors [two GPU minutes a day](https://huggingface.co/docs/hub/spaces-zerogpu). Recorded examples are the fallback.

## Engineering

- Python 3.12 package under `src/counselrag/` with `ingest`, `graph`, `retrieve`, `agent`, `evals` and `demo` modules.
- Tests run in GitHub Actions on a small committed fixture corpus. No test needs the full data or an API key.
- A `.gitignore` is added in step 2, before any data or keys exist locally. Secrets come from `.env`.
- The benchmark runner has a hard spending cap and caches every response.
- Each run saves the code version, data revision, prompts, model identifiers and raw outputs.
- Local models are served by Ollama, with constrained output where it is supported. Base and tuned models use the same serving setup.
- The original code is kept under the tag `v0-course-project`.

## Delivery

Each step is one pull request, reviewed separately for engineering and, where it touches evaluation, for methodology.

1. This design.
2. Project skeleton, `.gitignore`, automated checks, honest README, tag for the original code.
3. Ingest, SCDB matching and opinion text rules.
4. Answer key, controls, splits and sealing.
5. Citation extraction and resolution.
6. Overruling extraction. **Checkpoint 1.**
7. Graph store and typed tools.
8. First public demo: "Check a brief".
9. Text retrieval, agent loop and benchmark harness.
10. Choice of small model and cost pilot. **Checkpoints 2 and 3.**
11. Fine-tuning, only if checkpoint 3 or development results call for it.
12. Registration, then the one test run.
13. Full demo, results, dataset card and poster.

The [CS&Law 2027 poster](https://computersciencelaw.org/2027-cfp/) deadline is 9 February 2027. It accepts work in progress, so steps 1 to 6 would be enough for an honest submission.

## Decisions for the owner

- **Licence.** The repository has none, so others may not legally reuse it. Proposed: MIT for code, CC BY 4.0 for the new test set.
- **API budget** for frontier runs. The earlier estimate of $600 was for a larger design. The pilot replaces it.
- **Legal review** of the controls and partial overrulings, by two law students or lawyers. This would add more credibility than any other spending.
- **Registration.** Publishing the plan on OSF needs the owner's account.
