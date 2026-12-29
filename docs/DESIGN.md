# CounselRAG design

Status: version 3, 2026-12-24, revised after two rounds of engineering and methodology review. Nothing described here is built yet unless a section says so.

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

Unless the 95% interval for full graph minus flat list lies above zero, we attribute the gain to the extracted overruling records and not to graph structure.

**Exploratory: the size of the gap.** We report raw scores for the small and frontier models with text and with the graph, always all four together. Share of gap closed is

`(small+graph - small+text) / (frontier+text - small+text)`

Raw differences come first. The ratio is unstable when the starting gap is small, so whether to show it is decided from development data, before the test run. Scores are reported per question set and never pooled. With about 100 items per type, results by question type carry intervals of roughly ±9 to ±12 points and are only suggestive. We make no claim that the small model is "as good as" the frontier model. Showing that within 5 points would need about 940 questions if the two are truly equal and about 2,600 if the small model is 2 points worse, more than this design has.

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
| [Supreme Court Database](https://scdb.la.psu.edu/data/) (SCDB) | Build: identify real decisions, plurality status, presence of dissents. Evaluation: dispositions and the altered-precedent flag. | Treated as CC BY-NC. Downloaded by hand because the site refuses scripts, checked against a known checksum, never committed. The older file is read as cp1252, not UTF-8. |
| [Constitution Annotated](https://www.govinfo.gov/content/pkg/GPO-CONAN-2022/pdf/GPO-CONAN-2022-42.pdf) table of overruled decisions | Starting point for the answer key, and the list behind the "Check a brief" page. Never used to build the benchmark graph | Written by the Congressional Research Service. We found no copyright notice in it, and [works of the U.S. government have no copyright in the U.S.](https://www.law.cornell.edu/uscode/text/17/105) The page credits it and claims no endorsement. |
| [CourtListener](https://www.courtlistener.com/help/api/bulk-data/) | The bulk citation map (533 MB), used only to match controls. The table of citations (127 MB), for "Check a brief". Later: decisions after the cutoff. | Bulk files are open. The API needs a free token. |

We do not use the Caselaw Access Project website, because its `robots.txt` disallows automated access.

**Measured on 2026-12-24**
- COLD Cases has 498,975 Supreme Court rows. Most are one-line orders.
- 28,731 of 28,893 SCDB cases decided through July 2020 (99.4%) share a U.S. or `S. Ct.` citation with a row. Both forms are needed: U.S. citations alone match only 48.8% for 2010 to 2019.
- A shared citation is not enough, because short decisions can start on the same page. Both party names must agree as well, or one name and the date within a month. That leaves **28,694 matches (99.3%)**. The other 199 are listed as missing rather than given doubtful text.
- 90% of the matches had a single candidate. 512 were settled only by taking the longest text, and are marked `longest`. Two samples of 40 were checked by name and date, one random and one from the harder matches. All 80 were right, which still leaves room for an error rate of a few percent.
- Nineteen matched decisions have no single opinion of the Court, and the build report names them. In 14 of them, from 1793 to 1812, each justice spoke separately, as in *Calder v. Bull*. The source lacks the Court's opinion for *Ramos v. Louisiana* and *American Legion v. American Humanist Association*, *Montana v. Wyoming* is a decree, and in *Brendale v. Confederated Tribes* the justices divided differently on each part. In *Davy's Executors v. Faw* the Court's opinion is there but marked unclear, because remarks by two justices follow it.
- About 150 opinions, nearly all since 1980, speak for the Court only in some parts. In *Arizona v. Fulminante* the lead opinion dissents in one part, and an opinion labelled as a dissent speaks for the Court on that point. The labels apply to whole opinions, so the extractor must treat an overruling passage in such an opinion as unclear unless the part is known.
- Coverage is effectively nothing after mid-2020.

**Ingest.** Download one of the 32 files, keep all Supreme Court rows, delete it, move on. Keeping every row matters because seven overruled cases, including *Baker v. Nelson*, have no SCDB match by citation. Cases outside SCDB will be added by a general rule during citation extraction: a row that a matched decision cites becomes a case. That avoids picking cases by hand from the answer key. The full download took about 8 minutes and keeps 315 MB. The build takes about 35 seconds.

**Cutoff.** The first release covers decisions through the October 2019 term (July 2020). Every question, answer, page and dataset card says so.

### Which opinion text to use

Most cases (74%) have one combined text and nothing else. When separate opinions exist, the combined text is nearly always there too, so loading everything would count citations twice. Of the cases that had dissenting votes, 31% have only one text.

1. If the text is a slip opinion, divide it by the header on each page, such as "THOMAS, J., dissenting". This comes first because the dataset's own labels can be wrong: for *McGirt v. Oklahoma* they put a dissent inside the Court's opinion.
2. Otherwise, if separate opinions exist, use them and ignore the combined text. Check each one for other opinions inside it. In *American Legion*, the text labelled as one concurrence holds five opinions.
3. Otherwise divide the combined text at the lines that open each opinion, such as "MR. JUSTICE HARLAN, dissenting." Drop the syllabus and the lawyers' arguments before the Court's opening line. If no opening line is found, nothing is dropped, so some older texts still begin with arguments.
4. If SCDB records dissenting votes, look for the dissent: an opinion marked as one, a separate opinion that says it disagrees, or a note such as "JUSTICE PECKHAM dissents". If there is none, mark the Court's text `combined_unsplit`. Its author is unclear and it is never credited to the Court.
5. Take plurality status from the page headers in slip opinions, and from SCDB elsewhere, because the dataset almost never labels it.
6. When the type is unknown, tools say "opinion type unknown". They never guess.

**How well this works.** Some decisions have both a combined text and labelled opinions. Dividing the combined text and comparing it with the labels shows where the dissent text ended up (`python -m counselrag.ingest.check_split`). This measures rules 1 and 3 only. In the real build these decisions mostly use rule 2, whose labels we cannot check this way. The rules were also adjusted on these decisions, so this is not a blind test. Text missing from the last three columns was lost or left without a type.

| Period | Decisions | Dissent text found | Credited to the Court | Marked unclear |
|---|---|---|---|---|
| before 1875 | 233 | 66.9% | 1.1% | 8.7% |
| 1875-1945 | 868 | 90.4% | 0.3% | 2.4% |
| 1946-1969 | 1,374 | 95.9% | 0.4% | 0.5% |
| 1970-2009 | 2,764 | 94.6% | 0.6% | 1.1% |
| 2010 onwards | 216 | 89.7% | 0.2% | 0.0% |

As a check on the real output, the build report lists every text credited to the Court that says "I dissent". There are seven among about 27,500, and some of those are quotations.

Character offsets always refer to the cleaned text we store, which is saved with a version number.

### Graph schema

| Node | Key fields |
|---|---|
| `CaseNode` | stable id, name, all known citations, date decided (from SCDB, or from COLD Cases when SCDB has no match) |
| `Opinion` | type (majority, plurality, concurrence, dissent, `combined_unsplit`), author |
| `Passage` | character offsets, text |

| Edge | Meaning |
|---|---|
| `HAS_OPINION`, `HAS_PASSAGE` | Structure |
| `CITES` (Opinion to CaseNode) | One per cited case, with the count and how the citation was matched. The places in the text stay in the `mentions` table |
| `OVERRULES` (CaseNode to CaseNode) | One per passage that names both decisions. Scope (whole, part, unclear), evidence passage, which signal it is (the decision's own words or a later opinion), confidence |
| `DESCRIBED_AS_OVERRULED` (Opinion to CaseNode) | A later opinion says the case was overruled. Same fields, and the overruling case when named. |

Links to statutes and constitutional clauses are left for a later release. Every edge records its source, the extractor version and the supporting text. `CITES` starts at an opinion because a dissent citing a case is not the Court relying on it. The node is `CaseNode` because `Case` is a reserved word in the database.

Passages about the same overruling are not merged into one edge, because each has its own date and author. The tool joins them and says who reported the overruling and when. `Passage` nodes come with text retrieval in step 9.

### Resolving citations

A number lookup is not enough. In a sample of opinions since 2010, 41% of full U.S. citations (739 of 1,816) had blank page numbers ("576 U. S. ___"), and early opinions name the reporter ("6 Wheat. 204"). The work has two steps:

1. **Find** every citation (`graph/citations.py`), with the `eyecite` library plus rules for forms it does not know, such as "9 Wallace, 353". Citations are often cut in two by a line or page break.
2. **Decide** which decision each one means (`graph/cases.py`). Where both a page and a case name are given, they must agree. If they do not, the name is looked up in the rest of the volume and in the year, and failing that there is no link. Nicknames such as "The Prize Cases" are the exception: there the page decides. Without a page, the name and the volume or year decide. "Id.", "supra" and "163 U. S., at 541" are followed back to the decision cited before. Orders such as "certiorari denied, 510 U. S. 832" are left out, because they are not decisions.

Every link stores how it was made, so that weaker kinds can be left out later. The weakest rest on a page alone, or on a page and a party such as "United States". The answer key has its own citation finder, so the graph is never checked against itself.

**How well this works.** The program found 376,264 full citations and turned them, together with the short forms, into 307,295 links from an opinion to a decision. Two AI readers separately checked 200 full citations, 25 from each of eight periods. No person checked them. The sample has three gaps. It leaves out citations to orders. It leaves out short forms such as "Id." and "supra". And it leaves out every citation with words such as "overruled" nearby, because the author of the overruling extractor chose the sample and must not see those passages. Links near such words are therefore untested here.

| Opinions from | Right |
|---|---|
| before 1880 | 67 of 75 |
| 1880 to 2020 | 125 of 125 (an error rate of up to about 2% would still fit) |

Both readers named the same nine mistakes. We count one of them as right: a later editor had added a note about an 1870 case to an 1819 opinion, and the program left it out. The readers differed on three more, which also count as right here. Two were page headers in which a decision names itself, and one was a citation that may be to a state court. We then fixed the causes that came up more than once, which corrected four of the eight. The table shows the result before those fixes, because a sample that shaped the rules can no longer test them.

The sample cannot show what the program never found, so we also compare with CourtListener's own citation map (`python -m counselrag.graph.check_links`). It uses the same library, so a form that both miss stays hidden.

| Period | Of their links, we have | Of our links, they have |
|---|---|---|
| 1791-1799 | 2 of 7 | 2 of 4 |
| 1800-1824 | 69.7% | 56.9% |
| 1825-1849 | 92.6% | 71.8% |
| 1850-1874 | 91.0% | 39.5% |
| 1875-1899 | 97.5% | 90.0% |
| 1900-1999 | 98.9% to 99.5% | 95.7% to 98.1% |
| 2000-2020 | 99.3% | 96.5% |

This leaves out 493 links to *United States v. Detroit Timber*. The notice printed before each syllabus cites that case, and CourtListener counts it, but the Court is not citing anything there. Links in early opinions are the weakest part of the graph.

### Finding overruling links

A first test on 42 known pairs showed how much the wording varies:

| Search rule, within 600 characters | Pairs reachable |
|---|---|
| "overrul-" near a citation | 12 of 42 (29%) |
| "overrul-" near a citation or the case name | 22 of 42 (52%) |
| Wider wording near either | 34 of 42 (81%) |

These are ceilings on what a classifier could then find.

**How it works** (`python -m counselrag.graph.overrulings`):

1. Every decision that an opinion names gets a token, so "Smith v. Jones, 700 U. S. 1, 5 (1950)" becomes `§1§`. This includes bare names such as "Smith" once the case has been cited.
2. **Rules read the clear sentences**: "§1§, overruled by §2§", "we overrule §1§", "in §2§ the Court overruled §1§". They leave out wishes, refusals, questions, quotations, rulings on motions and objections, and what a statute or another court did.
3. **A small model reads the sentences that only point back**, such as "both cases were wrong, and they are now overruled". The rules have already settled who overruled something, and when. The model sees the passage with a letter before each older decision, and picks the letters that "they" stands for. It is Qwen3.5 4B on this computer, never Claude, because Claude is a system under test. A pick counts if the model gives the letter a chance of at least 0.7.
4. A link needs both decisions. The overruled one must be older, and the overruling one no later than the opinion that says so. Later descriptions count as much as the overruling opinion itself, because they often state plainly what the original left implicit. Each link keeps its sentence as evidence.

**Development results** (25 December 2026, before the key was sealed). 9,447 opinions contain "overrule" or "no longer". 8,598 of them also cite another decision that was matched, and 457 of those belong to test decisions and were skipped. In the other 8,141 the rules found 136 clear statements, and the model answered 35 questions in about a second each. Together that gave 76 pairs of decisions.

| | Result |
|---|---|
| Development cases with the right overruling decision | 53 of 88 (60%, interval 50% to 70%) |
| Of these, found in the overruling opinion itself | 34 |
| Found by the rules alone | 44 of 88 (50%) |
| The 40 cases that shaped the search wording | 22 of 40 (55%) |
| The other development cases | 31 of 48 (65%) |

The key follows the official table, which does not credit *Brown* with overruling *Plessy*. With that known correction it is 54 of 88.

**So recall misses the 0.80 that checkpoint 1 asks for.** The official check needs the sealed key and the random sample of 1,000 decisions. While these rules choose what the model sees, no better model could pass 60 of 88, counting *Plessy*. In the other 28 cases, no sentence says it in a form that the rules or the model get to see:

| What the overruling decision's opinions contain | Cases |
|---|---|
| The old case is named, but never in a sentence with "overrule" | 11 |
| Both in one sentence, but not as a plain statement by the Court | 7 |
| None of the search words anywhere | 5 |
| No link to the old case, because the citation was not recognized or the Court's opinion is missing | 5 |

In at least 18 of the 28 the old case is named in the text. A different way of choosing passages could reach those, so this is a limit of the method and not of the data.

**Precision: 73 of 76 pairs are right** (96%, interval 89% to 99%, counting the arguable one as wrong). Pairs in the key count as right.

| Found by | In the key | Outside it, right | Arguable | Wrong |
|---|---|---|---|---|
| Rules only | 40 | 16 | 0 | 1 |
| Rules and model | 5 | 0 | 0 | 0 |
| Model only | 9 | 3 | 1 | 1 |

Of the 22 pairs outside the key, 13 were read by Claude while working on the extractor. The passages of the other 9 also name a test decision, so a separate Claude agent read them and reported totals only. That mattered: before the last fix it found 6 wrong links among 14, where the 13 open ones had only 1. Five came from one sentence, in which a rule took a whole list of citations as overruled.

These numbers are kinder than a test would be. The rules and the cutoff were improved by reading development links, so both recall and precision were tuned on them. No lawyer checked the judgments. The first fair measurement comes from the test decisions, after registration.

**What was tried:**

- **The form of the question mattered more than the size of the model.** On 32 sentences with 37 overruled decisions:

  | Model and question | Right | Wrong | Missed |
  |---|---|---|---|
  | Qwen2.5 7B, yes or no for each decision, at least 0.5 | 35 | 59 | 2 |
  | Qwen2.5 7B, pick from a list | 29 | 10 | 8 |
  | Qwen3.5 4B, pick from a list | 32 | 11 | 5 |
  | Qwen3.5 4B, pick from a list, at least 0.7 | 31 | 4 | 6 |

  Asked yes or no, the 4B model almost never said yes. The sentences are 31 about development cases and one other. Claude wrote down the right answers by reading them, after it had seen some answers of the 7B model. The cutoff was chosen on these same sentences, and they were collected with an earlier version of the rules.
- **Names hidden.** With "Decision 1" in place of the names (`--masked`), the program also finds 53 development cases, 52 of them the same. The model itself picks 14 pairs from the key with names and 12 without, 11 of them the same. So there is no sign that it depends on knowing famous cases, but with so few picks this is a weak test.
- **Wider wording.** "Repudiated", "abandoned", "departed from" and similar words were tried as search words for the rules and the model. They added thousands of sentences and next to no new development case. That does not contradict the 81% in the first table: a passage within reach is not yet a sentence that says who overruled whom. "No longer good law", "no longer adhere to" and similar words added three cases, and are used.
- **Sentences that do not name the later decision**, such as "§1§ has long been overruled", are left out. They could have added at most 7 development cases. Where the model had to say which decision was meant, it said yes to most decisions nearby, and of the 9 clear sentences outside the key that were read, 2 were right.
- **Separate opinions** count when they describe an earlier overruling, or when a justice joins the Court in overruling a case. "Today the Court overrules §1§" does not count, because in a dissent it is mostly an accusation.

**What skipping costs.** Later opinions often state plainly what the original left implicit. Those that belong to test decisions are not read yet, so some development cases may be missed for that reason only. A sentence that also names a test decision, in full or by its short name, is used, but its text is not stored or shown. Where the model picks a test decision, the pick is dropped.

SCDB's altered-precedent flag is **not** used here. It marks nearly every overruling decision in the answer key, so using it would hand the extractor most of the answer.

### Two graphs, kept apart

| | Benchmark graph | Product graph |
|---|---|---|
| Overruling links | Extracted from opinion text only | Extracted links, plus the official table, plus a short hand-made list of notices |
| Notices | None | Overrulings after July 2020 and well-known displacement by amendment or statute |
| Used in | Every reported score | The public demo |

Every link in the product graph shows its evidence.

**Until results are published**, the product graph uses only the official table as issued, plus notices. It never uses our corrections, the split or extracted links, so the demo cannot reveal test answers or extraction scores.

### Storage

Parquet files are the source of truth. The graph loads into [LadybugDB](https://github.com/LadybugDB/ladybug) 0.24.1, pinned: the MIT-licensed fork of the archived Kuzu project, which runs inside the application and speaks Cypher. The real tables (30,766 cases, 41,809 opinions, 307,292 citation edges) load in under a second and take 20 MB, before any overruling links. The fork is young, so all access goes through one small interface that DuckDB could back instead.

### Retrieval

Built, except that the models are not chosen yet. The vectors for the whole collection are made with the first candidate, `granite-small`. `python -m counselrag.retrieve.build` makes the indexes, and one function, `search_passages`, uses them.

**Passages.** There are 494,341, with a median of 1,300 characters, which is about 285 tokens. A cut follows a paragraph if one ends between 600 and 2,000 characters, and otherwise a sentence. 88% of the cuts are at a line break, and 0.4% are inside a sentence, where the text goes on for too long without the end of one. The table holds positions, not text, so a passage is always read from the stored opinion.

**Keyword search** is BM25. A citation counts as one word however it is written, so "347 U. S. 483", "347 US 483" and an old reporter's "6 Wheat. 204" (19 U.S. 204, or 19 U.S. (6 Wheat.) 204) are all found. The name, year and citations of a decision are indexed with each of its passages, because an opinion rarely names itself.

**Vector search** compares the question with every passage. In a one-off trial with random numbers of the same size that took 20 to 45 milliseconds, so there is no approximate index that could miss some. The model also reads a line with the decision's name, citation, year and opinion type.

**Together.** The two lists are merged by reciprocal rank fusion, a cross-encoder reranks the best 50, and its order is merged with the order before it. A date limit must be a date or a year, and anything else is refused, because a limit that was misread would let later decisions through.

`python -m counselrag.retrieve.check_search` tries all this on neutral questions, which are made from the opinions and never ask whether a decision still stands. The numbers are the share of questions with a right passage among the four returned:

- *itself*: given a decision's name, citation and year, a passage of that decision
- *citing*: for the same question, a passage in which another decision cites it. *Decisions* is how many different ones the answer shows on average.
- *name only*: the same, given only the name
- *exact words*: given 25 words in a row, the passage they come from
- *name and words*: given a decision's name and five words from it, the passage they come from
- *same case*: given 40 words of one opinion, a passage of another opinion in the same case

**Keyword search alone, on the whole collection**, with 200 questions of each kind. The other rows change one rule:

`check_search --keywords-only --each 200 --rules one --rules no-limit --rules citations-anywhere`

| | Itself | Citing | Decisions | Name only | Exact words | Name and words | Same case |
|---|---|---|---|---|---|---|---|
| Usual rules | 94.5% | 100% | 2.05 | 67% | 99% | 60.5% | 42% |
| `one` passage from a decision, not two | 94.5% | 100% | 3.01 | 75% | 99% | 50.5% | 44.5% |
| `no-limit` for one decision | 94.5% | 47% | 0.86 | 46.5% | 99% | 73.5% | 41.5% |
| `citations-anywhere` | 94.5% | 98% | 2.00 | 67% | 99% | 60.5% | 42.5% |

**All parts, on a sample** of 6,222 passages, with 60 questions of each kind, `granite-embedding-small-english-r2` and `ettin-reranker-32m-v1`. The rows with a name in code style change the rules of the full search:

`check_search --model granite-small --sample 6000 --each 60 --batch 16 --rules heading --rules one --rules one heading --rules reranker-alone --rules reranker-alone heading --rules citations-anywhere`

| | Itself | Citing | Decisions | Name only | Exact words | Name and words | Same case |
|---|---|---|---|---|---|---|---|
| Keywords | 100% | 100% | 1.33 | 87% | 100% | 65% | 72% |
| Vectors | 100% | 20% | 0.22 | 17% | 70% | 32% | 52% |
| Merged | 100% | 100% | 1.37 | 57% | 95% | 42% | 60% |
| **Merged and reranked, the full search** | 95% | 100% | 1.53 | 73% | 100% | 58% | 67% |
| `heading`: the reranker reads name, citation and year too | 100% | 100% | 1.37 | 67% | 100% | 60% | 65% |
| `one` | 98% | 100% | 1.73 | 75% | 93% | 42% | 70% |
| `one heading` | 100% | 100% | 1.72 | 73% | 93% | 40% | 68% |
| `reranker-alone`: the order before it does not count again | 90% | 100% | 1.65 | 82% | 100% | 67% | 67% |
| `reranker-alone heading` | 100% | 100% | 1.42 | 67% | 100% | 77% | 67% |
| `citations-anywhere` | 83% | 80% | 1.15 | 73% | 100% | 58% | 67% |

**All parts, on the whole collection** of 494,341 passages, with 100 questions of each kind and the same two models:

`check_search --model granite-small --reranker ettin-32m --each 100 --rules heading --rules one --rules reranker-alone --rules citations-anywhere`

| | Itself | Citing | Decisions | Name only | Exact words | Name and words | Same case |
|---|---|---|---|---|---|---|---|
| Keywords | 93% | 100% | 2.07 | 64% | 98% | 64% | 37% |
| Vectors | 98% | 25% | 0.29 | 18% | 34% | 26% | 25% |
| Merged | 94% | 100% | 2.09 | 54% | 84% | 42% | 31% |
| **Merged and reranked, the full search** | 58% | 100% | 2.95 | 72% | 97% | 54% | 33% |
| `heading` | 100% | 100% | 1.97 | 58% | 97% | 63% | 32% |
| `one` | 61% | 100% | 3.33 | 74% | 91% | 44% | 36% |
| `reranker-alone` | 29% | 100% | 3.30 | 83% | 97% | 44% | 35% |
| `citations-anywhere` | 51% | 96% | 2.60 | 72% | 97% | 54% | 34% |

With 100 questions, a difference of less than about 12 points can be chance. The whole collection shows something that the sample hid: when a question gives a decision's name and citation, the full search returns a passage of that decision in only 58% of cases, because passages that cite it take the places. If the reranker also reads the heading, that is 100%, but the answers then show fewer of the decisions that cite it (1.97 against 2.95), and those are the ones that say whether it was overruled. Development questions decide which matters more.

**On the sample, the full search was not better than keyword search alone** in any of the shares, though its answers show slightly more of the decisions that cite a case. One variant, `reranker-alone heading`, is ahead of keywords on one kind, name and words, with 77% against 65%. These questions reuse words from the opinions, which favours keywords, and with 60 questions a difference of less than about 15 points can be chance. Vector search should help where a question describes a case in other words, and that is still to be shown on development questions.

What the tables say about the rules:

- *At most two passages from one decision*, unless there is nothing else. Without a limit, a question that names a decision mostly gets that decision's own passages. One passage instead of two shows more decisions, but it more often misses a particular passage of the decision that was named. Two stays until development questions decide.
- *Passages with the citation that was asked for come first.* Without this rule the full search shows no citing decision in one of five such questions, because the models prefer decisions with similar names.
- *Merging the reranker's order with the one before it* is not shown to help. The rows without it are as good or better, by amounts that can be chance. This is also to be decided on development questions.

The rules were chosen on questions of these kinds, so the tables are not a blind test.

The embedding model and reranker are chosen in step 9 from open-weight models that run on the laptop, by recall at 10 on development questions, and then frozen. The candidates are listed in `models.py`, each pinned to a revision, with a permissive licence and no code of its own to run. Speed was measured on 2,000 passages with nothing else on the graphics chip. `python -m counselrag.retrieve.build estimate --model NAME` repeats this, but it adds the line about the decision, which these figures leave out, so it will be a little slower:

| | Licence | Passages a second | Whole collection |
|---|---|---|---|
| `granite-embedding-small-english-r2` (48M) | Apache-2.0 | 112 | 1.2 hours, 380 MB |
| `bekko-embedding-v1-a25m` (123M, 25M of them active) | MIT | 97 | 1.4 hours, 380 MB |
| `modernbert-embed-base_finetune_512` (149M), trained by the Free Law Project on American opinions | CC0 | 32 | 4.3 hours, 760 MB |

The rerankers are `ettin-reranker-32m-v1` and `ettin-reranker-68m-v1`, both Apache-2.0. This is also the core of the text-only baseline, so it gets the same care as the graph.

### Tools

Small models write unreliable graph queries, so every model gets the same fixed operations. Each accepts several cases at once. Case lists return at most 20 ranked results plus a total count. `search_passages` returns at most four passages per call, so one search cannot use up the retrieval budget.

| Tool | Text search | Flat list | Citations only | Full graph |
|---|---|---|---|---|
| `find_case(name_or_citation)`: up to five candidates with name, citation and year | yes | yes | yes | yes |
| `search_passages(query, case_ids?, before?)`: `before` leaves out that day too | yes | yes | yes | yes |
| `overruling_records(case_ids, as_of?)`: links with date, scope and evidence | | yes | | yes |
| `citing_cases(case_ids, opinion_type?, after?, before?)` | | | yes | yes |
| `cited_cases(case_ids, opinion_type?)` | | | yes | yes |

Choices made when the tools were built (`graph/tools.py`):

- The 20 places in an answer are shared fairly between the cases asked about, and each case has its own total. Decisions that cite a case most often come first, then the newest. Later fame plays no part in this order, because it would reveal what came after the date in a question.
- `find_case` says how it found each candidate, such as "citation and name" or "part of the name", so that one party in common does not pass for a match. Its candidates with equally good names are ordered by how often they are cited.
- `after` and `before` leave out the day itself, and `as_of` includes it. What counts for `as_of` is when a decision was overruled, not when an opinion said so: a 1960 opinion that reports a 1940 overruling answers a question about 1950, marked `reported_later`. An overruling after `as_of` never appears, not even in a count. If no passage names the overruling decision, its date is unknown and the answer says so. If another overruling was left out because of its date, a later passage without a name is left out too, because it may mean that one.
- When opinions are filtered by type, the answer says how many were left out because their type is unknown.
- 17 source rows hold two decisions that were reported together, so two cases share one text. `citing_cases` counts such a text once and names both decisions, because two entries would make one opinion look like two.
- Answers reach the model as compact JSON: empty fields are left out, and a case is named once in each answer.
- Without a table of overruling links, `overruling_records` fails instead of finding nothing, since an empty answer would look like "never overruled".

Notes such as "overruled by X on date Y" appear on passages in both the flat list and full graph conditions. Those two conditions differ only in `citing_cases` and `cited_cases`.

**Limits, equal for all models:** six tool calls and 6,000 tokens of retrieved text per question. Reasoning tokens are not capped equally, because models use them differently. They are measured and reported.

Choices made when the loop was built (`agent/`):

- 6,000 tokens are counted as 24,000 characters of whatever the tools return, because each model counts tokens in its own way. Case lists hold more tokens per character than prose (about 2.5 characters a token against 3.8), so the tokens of the longest prompt are reported too. If an answer would go over the limit, results are left out from its end and the model is told how many.
- A call with a mistake in it counts, and the model is told what was wrong. A list with one item may be written without brackets, and empty arguments are ignored, because small models do both.
- The same holds for a call that Ollama cannot read. Qwen3.5 4B sometimes writes three calls at once and leaves the name of the tool out of the last one. Ollama then reports a server error and throws the whole reply away, and asking again gives the same error. Replies are therefore read in pieces: the calls before the broken one are carried out, and the broken one counts as a mistake. For Granite, Ollama holds all calls back until the reply ends, so there the whole reply counts as one broken call. That has not happened so far. The number of tokens of such a reply is not known and is stored as 0.
- **A run cannot be repeated exactly**, although the temperature is 0 and the seed is fixed. Two development questions were asked four times, twice with the same program. The tools used, the verdict, the overruling decision and the year were the same each time. The explanations were not, and for one question neither were the arguments of a search. Such a change can lead to another answer, so a small difference between two runs can come from this alone. How large it can be has not been measured.
- When there is no overruling record, the tool says that the records are incomplete and that the text should be searched too. That is true, and without it the model took an empty record for an answer.
- Single-shot retrieval gets as many passages as fit into the same 24,000 characters, so it is not held back by reading less.
- All conditions with tools have the same instructions, word for word. What differs is the list of tools and what they return: only `list` and `graph` have the notes about overrulings on passages and the advice about incomplete records. The closed-book and single-shot conditions share every sentence that is not about tools, and get the same free turn before the answer, so a model that can think may do so in every condition.
- Notes and passages can show overrulings from after the date in a question, always with their dates. Text search returns later opinions too, so no condition is spared this.
- An error in the program stops the run. Only mistakes in the model's own calls are reported to the model. If the model server does not reply after three tries, that is noted, and the question is asked again when the run is continued. Three such questions in a row stop the run.
- Each answer is stored with a hash of the code (which holds the instructions, tool descriptions and limits), the questions, the graph and the search index, and with the version of the model file. A stopped run goes on only if all of them are the same.
- The lookup without a model knows how the questions are worded. It uses the name together with the citation, and searches a judge's note only among the decisions of the year that the question gives. The first version ignored the name and the year, and would have made language models look more useful than they are.
- The instructions were changed in three rounds, after reading wrong answers of Qwen3.5 4B to development questions, half of them about overruled decisions. Every change of the instructions applies to all conditions:

  | Version | Written after the mistakes of | What it added |
  |---|---|---|
  | `answer-1` | | |
  | `answer-2` | `graph`, which stopped at an empty record, and called an overruling "in part" when the record did not say how much was overruled | Search the text before saying that nothing overruled a decision. If it is unclear how much was overruled, answer `overruled` |
  | `answer-3` | `text`, which named decisions that only report an overruling, and gave citations it had not read | Name the decision that did it. Copy names, citations and years from what was read |
  | `answer-4` | both, which settled after one search, and misread "today the Court overrules" in a dissent | Search the text at least twice with different words. If a passage says that the Court overrules a case today, it means the decision that the passage is from. In a dissent this can be an accusation, so look for the Court's own words too |

  Right answers on development questions:

  | | `answer-1`, questions 1 to 40 | `answer-3`, questions 1 to 80 |
  |---|---|---|
  | Lookup without a model | | 65 |
  | `graph` | 32 | 61 |
  | `text` | 29 | 58 |

  None of these differences is larger than chance would explain. With `answer-3`, for example, `graph` minus `text` is 4 points, with an interval from -5 to 13.
- **A placeholder misled the models in these trials.** To keep test cases from the author, 47 of the 146 records had their passage replaced by the words "(names a decision of the test part)", and models read those words too. With `answer-3`, `graph` got 7 overruled cases wrong although it had a record, and 5 of those records had the placeholder. With `answer-1` it was one. Without it, `graph` could have had at most 66 of 80 right, against 65 for the lookup, so the picture is the same. The placeholder is now left out. At registration the records are made again with all passages.
- **`list` and `graph` got a round of their own.** After those mistakes, two more things about the records changed: the label "unclear" is left out, because models took it for a doubt about the overruling, though it only means that nobody said how much was overruled. And a note says what a result means. `text` has no records, so it has one round for the output of its search still to come, after the next trial.

### Answers

The model returns a fixed structure: status, the overruling case and year where relevant, supporting citations and a short explanation. The answer is always a separate last step in a fixed JSON format, with the explanation first. Models that can think do so before their tool calls but not in this step, because the small model once thought until no room was left for its answer. An answer in the wrong form is not repaired. It counts as "no usable answer" and is reported.

Status is one of:

| Status | Meaning |
|---|---|
| `overruled` | By the date in the question, the Court had overruled the decision |
| `overruled_in_part` | By that date, the Court had overruled only part of it. If it is not clear whether all of it was overruled, the answer is `overruled` |
| `no_overruling_found` | The collection contains or mentions the decision, and by that date nothing in the collection overruled it |
| `cannot_determine` | The decision appears nowhere in the collection, or the date is after the collection ends (31 July 2020) |

Every model gets these definitions in the same words. They are fixed and published with the questions, in `QUESTIONS.json`. In the two gold-evidence conditions the model sees only a few passages, so there `cannot_determine` also means that the passages do not settle it, and the prompt says so. A deterministic check then confirms that every cited case exists and was actually retrieved.

### Models

- **Small candidates:** Granite 4.2 3B and 8B, Qwen3-4B and Qwen3.5 4B, all Apache-2.0. **One is named as the primary model before registration**, chosen on development questions. A second is exploratory.
- **Frontier:** Claude Opus 5.6, with the effort level reported and a small effort sweep on development questions.
- **Reading model for the graph:** Qwen3.5 4B also finds what "it" and "they" refer to when the graph is built (see "Finding overruling links"). Every system that uses the graph gets the same links.
- **Fine-tuned:** the small model after training on this task, and a ready-made legal model. See [Fine-tuned models](#fine-tuned-models).
- **Historical baseline:** the original fine-tuned Gemma 2B, on development questions only.
- **Tuning effort:** each model and each main condition (`text` and `graph`) gets the same number of rounds of prompt adjustment on development questions, and the rounds are logged. A change made because of one condition's mistakes applies to all.

**No text by Claude is a training target.** Anthropic's [usage policy](https://www.anthropic.com/legal/aup) prohibits using outputs to train a model without prior authorization. How the training examples are made instead is described under [Fine-tuned models](#fine-tuned-models).

**Claude does not write test questions**, because it is one of the systems being tested. Questions come from templates. Where a question describes a case without naming it, the description was written by a judge.

### Fine-tuned models

There are two ways to make a small model better at law: give it better tools, or train it. This part compares them. It is exploratory. H1 is tested with the untuned model only.

| | Text search | Full graph |
|---|---|---|
| **Small model, untuned** | H1 baseline | H1 system |
| **Same model, fine-tuned by us** | Does this training help as much as the graph? | Do training and the graph add up? |

The four systems are compared once, on the overruling set in the registered test run. The trained model is chosen and fixed by hash before registration. Scores on the development groups kept for checking are only used to choose it, because about 85 questions are too few to tell four systems apart. If checkpoint 1 fails, the graph contains the official table, so the graph column is only an upper bound here too, and the text column can still be read.

**A ready-made legal model** runs beside them: [Saul-7B-Instruct](https://huggingface.co/Equall/Saul-7B-Instruct-v1) (MIT), a Mistral 7B that was trained further on legal text ([paper](https://arxiv.org/abs/2403.03883)). It was not trained to call tools, so it gets the closed-book and single-shot conditions. It is a point of reference only. It also differs from our model in its base model, size and age, so its score does not show the effect of legal training alone. Its training data includes U.S. court opinions, so its closed-book score can be partly memory.

**Which model we train.** Training runs on the laptop, so it costs nothing. That rules out Qwen3.5 4B for now: training it with Apple's `mlx-lm` is [reported](https://github.com/ml-explore/mlx-lm/issues/1206) to run out of memory on the same kind of Mac, while Qwen3-4B trained in about 8 GB there. So the candidates are Qwen3-4B and Granite 4.2 3B. If one of them, untuned, comes within 5 points of the best candidate, it also becomes the primary model, so that the whole study rests on one model. If both do, the higher score wins.

- The score is the mean of `text` and `graph` on the development overruling questions, after every candidate had its rounds of prompt adjustment. It is never the difference between the two, because that would pick the model on which H1 looks best. Five points is a preference: so few questions cannot show such a difference reliably.
- The primary model, the prompts and the tools are fixed before any training starts.
- If neither comes that close, the fine-tuned model is compared with its own untuned version. That is then a separate pair of runs, and not H1.

**Training examples:**

- They come from development groups only. There are about 60 groups with about 90 overruled decisions. Half of the groups are used for training, and the other half only to choose between the training runs.
- Nothing in an example names or comes from a decision on the held-out list or in the checking half. That holds for passages, overruling records and case lists alike. Such entries are taken out without a placeholder.
- So few cases would be learned by heart. Most examples are therefore renamed copies, in which parties, citations and years are replaced by invented ones, in the question and in everything that the tools return. That teaches the model to read and copy, and not to remember. None of the invented names is used in the renamed copy of the test. For the fine-tuned model that test says less about memory, because it was trained on such copies.
- Half of the examples are decisions that still stand, as in the test, with later passages that only cite, limit or distinguish them.
- Half use text search and half the full graph, with the same cases in both. The other conditions are not trained.
- What the model learns to write is made by a program, and no text by a language model is a training target, by Claude or any other:

  | Part | Overruled | Still stands |
  |---|---|---|
  | Tool calls | From the words of the question: name and citation, or the description and the year | The same |
  | Label | The official table. Cases where our key corrects the table are left out | Our controls, see below |
  | Explanation | The sentence of the opinion that settles the question | One fixed sentence that the owner writes |

- An overruled example is kept only if its tools returned the sentence that settles it. Otherwise the model would learn to state what it has not read. A case that drops out in one condition drops out in the other too, together with its control, and the numbers are reported. No example may be cut to fit, because the answer stands at its end.

**Open: labels of decisions that still stand.** The official table has no entries for these, and it is incomplete, so "not in the table" is not enough (see [The answer key](#the-answer-key)). Our controls were checked, but the readers were Claude models. Their readings would only decide which decisions are used, and none of their words would be trained on. Before training starts, the owner either accepts that or confirms the roughly 40 decisions personally.

**Rules.** Training uses LoRA, which leaves the model as it is and trains a small addition. At most three training runs are tried and all are reported. The untuned and the fine-tuned model are converted and compressed in the same way, because that alone can change the answers. If the trained model is the primary model, H1 uses that same converted untuned file, and it is made before the prompt rounds.

**What the result can show.** The program that writes the training examples may be better at one condition than at the other. If training helps `text` and `graph` by different amounts, that is therefore no proof about the graph. If it helps little, that shows only that this small training did not.

## Benchmark

### Test sets

| Question type | Items | Where the answer comes from | Why it is independent of the graph |
|---|---|---|---|
| **Overruling: status, by which case, what year** (H1) | About 370: 185 overruled, 180 controls | Corrected answer key | Benchmark graph links come only from opinion text |
| Status as of an earlier date | 100, analysed separately. Half ask about a date before the overruling, and half about a date after it | Answer key dates | As above. These reuse H1 cases, so they never count as extra H1 items |
| Single fact: how the Court disposed of the case | 100, spread evenly over four outcomes and generated locally by script, because SCDB's terms are non-commercial | SCDB disposition | Disposition is not loaded into the graph |
| True and false premises | 100. "Which decision overruled X?" and "Y overruled X. Is that correct?", each asked about 25 overruled cases and 25 controls. The premise is true in 37 and false in 63, scored separately | Answer key | As for the overruling set. A false premise contradicts the graph |
| Unanswerable | 100. Half name a case that does not exist. Half ask about a date after the collection ends | Known from how the question was made | No edge holds the answer |

There are 40 development questions of each extra type. `python -m counselrag.evals.questions` writes all of them from templates once the key is sealed, and publishes fingerprints of the test files. It also draws the 1,000 random decisions for checkpoint 1, leaving out every test case and every decision that settles one.

We dropped counting questions, because the graph's own totals would be the answer. Chains of overrulings are too rare to test (five or six cases), so they become worked examples.

**Described cases.** At least a third of the overruling questions describe the case without naming it, because keyword search nearly solves questions that name it. The descriptions are the short notes that judges put in brackets after a citation, such as "(holding that a search needs a warrant)". CourtListener publishes them. We take the most typical note that is 9 to 45 words long, and drop any that names the case or hints at what became of it. Quotation marks and brackets inside a note are removed, because controls had more of them. An overruled case and its control are both described or both named, so the form of a question says nothing about its answer.

**No shortcuts.** An agent review of the first version found that several question types gave their answers away. Among the dated questions, "at least 27 years have passed" was right 87 times in 100, and the wording of every false-premise question fixed its answer. Now every type is made in matched halves:

- Dated questions come in pairs, one asked before an overruling and one after another. Both ask about the same number of years after the case, and the two cases are as close in age as possible.
- Each premise wording has the answer "overruled" as often as "not overruled".
- Each outcome appears equally often in every decade, because outcomes changed over time.
- Names come from one source and in one style for both sides.
- Questions about invented cases are worded and dated like the main questions. Each invented name is a real one with one party exchanged, checked so that no case name in the source contains both parties, on a page where no decision starts.

A second review found that this last type still had a wording of its own, which is why the rule now covers all types together: no wording has the same answer more than half of the time, unless the date itself decides.

### The answer key

The official table is a starting point and not the truth. By its own account it does not necessarily reflect the current state of the law. We confirmed two kinds of problem in it:

- **Missing entries.** *Austin v. Michigan Chamber of Commerce* is absent, although *Citizens United* overruled it.
- **Surprising entries.** *Plessy v. Ferguson* is listed as overruled by a 1983 case and not by *Brown*.

So we publish a corrected key in which every added decision has a quotation from it. If more than one decision overruled a case, any of them is accepted. Candidates are decisions that a later opinion credits with the overruling, or that both readers named. Two readers then judge each one from its own words. A candidate that is not settled is not added. Its case is then left out of the dated and premise questions, and in the main set only its status is scored, not which decision overruled it. The table lists 276 distinct overruled cases before the cutoff.

**Controls** are decisions for which we found no Supreme Court overruling through July 2020.

- **Reading.** Two readers must both answer "not overruled" from passages in later opinions. A decision that no later opinion mentions cannot be a control, because nobody could check it.
- **Finding the passages.** A separate search, not the extractor, looks for overruling language near the citation, the old reporter citation ("8 Wall. 603" for 75 U.S. 603) or the party names. Where there is none, the readers see the latest mentions.
- **Left out.** Decisions overruled or openly abandoned after the cutoff, decisions the table names on either side, and a second decision between the same parties within five years of a listed one, because it usually falls with the first. Every control dropped after reading is logged and counted.
- **Hard cases.** At least a quarter of the controls must have overruling language near a later citation, such as "we decline to overrule".
- **Matching.** Controls match overruled cases on decade, issue area, dissenting votes, number and length of opinions, and Supreme Court citations, both before the overruling date and in all. Citation counts come from CourtListener's citation map and not from our own extraction, so the graph being tested does not shape the test set. Only the Supreme Court's citations are counted, because the dates of other courts' opinions are in a separate 55 GB file.
- **Parts.** Each control joins its matched case's group for splitting and resampling. Its passages never come from a decision that settles a case in the other part.

An overruled case is confirmed when two readers see the overruling. If they rely only on hints in a separate opinion, the owner decides. Overruled cases without a control are marked and scored separately, because the two sides must stay balanced.

**Scope.** In the main score, `overruled` and `overruled_in_part` both count as correct for an overruled case, because the official table marks some partial overrulings as whole. Scope is scored separately.

**No lawyer has checked the labels.** None is available for this release, and the dataset card and every result say so. The substitute is weaker but open to inspection. Two readers judge each passage separately, following [written instructions](READING.md), without being told which cases are supposed to be overruled. A program checks that every quotation is really in the passage. Overruled cases they do not settle get a third reading with more passages, and doubtful controls are replaced. The owner decides what is still open and spot-checks about 50 more, on a page that does not say what the readers answered or which items are open. (Open items can have somewhat longer passages.) If the owner does not confirm a label, including by answering "can't tell", the case is scored separately as contested. The three readers are AI agents (Claude models), and Claude is also a system under test. We disclose that, and publish the quotations so anyone can check them. Review by legally trained readers is the first planned improvement.

**What the readings showed** (measured 2026-12-25, before the owner's review):

- The first two readers agreed on 92.0% of 615 items about whether a case was overruled (Cohen's kappa 0.85). When 40 settled items were hidden among later ones, a reader gave the same answer as before 98.8% of the time.
- 253 of the 276 listed cases were confirmed from a passage. 23 items went to the owner, including 22 cases that nothing else settles. One case has no usable passage and is left out.
- 15 open items were read once more, because an opinion often cites a case once and then uses only its name, and the first search missed those mentions. Nine were settled.
- Later opinions or both readers pointed to 30 overruling decisions that the table does not credit. One was confirmed: *Brown* for *Plessy*. Readers rejected 24 and did not settle one. Four never mention the earlier case, so nobody could judge them. Five more decisions were named by a single reader. The ten cases in these last three groups are marked as unsure.
- One entry in the table is a separate opinion and not a decision: Justice Powell's in *Johnson v. Louisiana*. It is left out.
- The table is incomplete. Of 382 candidate controls that were read, both readers independently saw that the Court had overruled or abandoned 22, although the table does not list them. A "never overruled" label taken from the table without reading would often be wrong. In all, 64 candidates were dropped, three of them because the review agent found that later decisions had rejected or left behind their rule.
- 264 overruled cases have a control. Seven others are outside SCDB, and five lost theirs in the last checks. 138 controls have overruling language near a later citation.
- The classifier that sees only metadata reaches 53.8% on all pairs and 51.4% on the test part, where chance alone varies by about 2.6 points. With the first set of controls, matched on fewer features, it reached 58% to 60% on the test part.

**What an agent review changed.** The first set of controls had three faults, all found by a reviewer checking the data. The search missed old reporter citations, so 119 controls had been accepted with nobody reading anything, and at least one of them had in fact been overruled. Another control had been read, but was a second decision in a listed dispute that very likely fell with the first. Matching ignored the number of opinions and dissenting votes. The owner's page showed first the passage that a reader had relied on. All three were fixed before the owner saw the page.

### Splits and sealing

- Splits are by *group*: all cases linked through a shared overruling decision stay together, and so do a case and its overruler when the overruler was itself overruled later. The 276 cases form 218 groups.
- About 60 groups (about 90 cases) go to development. They are the groups that somebody working on the extractor has already seen: the 40 cases the engineering reviewer sampled, every case named in this document, the code, the notes or the reviews, and every case seen while the key was built. None was drawn at random, so development cases are on average better known than test cases. That leaves about 185 overruled cases for testing.
- The split is fixed last, at sealing, so that a case seen by accident can still move to development.
- The key is built and frozen **before** overruling extraction starts, and its SHA-256 hash is committed.

**The seal prevents tuning. It does not keep secrets.** The official table is public, and AI agents may already know many overrulings. What stays sealed is the split, our corrections and the controls. So:

- The corrected test key, the list of controls and every copy of the table made during research are kept in one folder outside the repository. Extraction agents are told not to open it, get no web access, and have their session logs kept so that this can be checked.
- The extractor's rules, prompts and examples contain no case names or citations from outside the development part. A script checks this against the key.
- Extraction is also scored with party names and citations replaced by neutral labels. If the two scores differ clearly, the classifier is relying on memory, and the masked score becomes the main one.
- The extractor is not run on test opinions before registration.
- The extractor is frozen by commit at checkpoint 1. The test part is then used once, after registration, to score both extraction and the models. A correct link that the key lacks counts towards precision, but the key itself is not changed after sealing.

### Rules against fooling ourselves

1. **No answer may come from the same source or extraction step as the graph edge that would answer it.** Shared identifiers, names and dates are allowed and are listed in the dataset card.
2. **Controls are never screened using the graph's own output.**
3. **A classifier that sees only case metadata must score at most 55%** on the overruling set, where 50% is chance. `build balance` runs it, tested on groups it has not seen. A second one sees only the words of the questions, and also tries to tell invented cases from real ones. All scores are published.
4. **Models are compared only on the same questions and conditions**, with the same corpus, tools and limits.
5. Every question states its as-of date, normally July 2020, since frontier models know later law.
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
| Gold evidence with the overruling passage removed (correct answer: `cannot_determine`) | yes | |
| Lookup with no model | yes, no model runs | |

That is about 4,200 runs for a model that does everything, plus about 1,700 for ablations and the renamed copy. On this laptop, one call with a prompt of about 4,500 tokens and a 200-token answer took 11 to 13 seconds with 2B and 4B models. Longer reasoning or an 8B model takes longer. So the primary small model needs roughly 20 hours for single calls and up to two or three days with tool use. This costs nothing but time.

**The frontier model runs on a fixed random subset** of 100 to 150 overruling items, in five conditions: closed-book, single-shot retrieval, agentic text search, full graph and gold evidence. Small-model scores are reported on the same subset beside it. H1 compares the small model only with itself, so the main result needs no paid runs.

**Ablations** use the primary small model on the overruling set only: randomly rewired `CITES` edges, and 10% of `CITES` edges deleted.

**Memorisation.** We report closed-book scores for every question, split results by how often a case is cited, and test a renamed copy of about 300 items in which parties, citations and dates are changed in both the text and the graph.

### Scoring and statistics

- For the overruling set, an answer is right if it says rightly whether the decision was overruled, and if so names the overruling decision and the year. Whole or in part is scored separately (see "Scope" under [the answer key](#the-answer-key)). No AI judge is involved.
- An answer that lists several overruling decisions, or says that nothing overruled the case but names a decision that did, is wrong. The case asked about may be cited too. Lists of citations are always noticed. Of 500 made-up lists of two names beside one right citation, 43 were not, because party names contain commas and "and" as well.
- The model names one overruling case. If several overruled the decision, any of them is right, with its own year. The case is right if its citation is, or if both parties and the year are. A wrong citation beside a right name is counted by the citation check, not here.
- Where the key is unsure which case did the overruling, only the status is scored.
- Correct, wrong and declined rates are reported separately.
- The bootstrap interval, which resamples groups, decides H1. McNemar's test on the same questions is reported beside it.
- With 380 items and 80% power, H1 can detect a difference of about 8 points if the systems disagree on 30% of questions, and about 9 points at 40%. The real disagreement rate comes from development data.
- Cost per correct answer, median and 95th-percentile latency, and the cost of building the graph are all reported.

## Checkpoints

The thresholds are judgement calls, set now. Decisions use the point estimate, and the interval is always published beside it. Each checkpoint allows at most three attempts, and all attempts are reported.

| | Question | Measured on | Continue if | Otherwise |
|---|---|---|---|---|
| **1** | Can overruling links be extracted from text? | About 90 development cases (recall interval about ±9 points) | Recall at least 0.80. Precision at least 0.90, measured on development overruling decisions plus a fixed random sample of 1,000 other decisions, drawn from outside the test groups when the questions are written. Links missing from the key are judged by reading the passage. Recall is also reported without the 40 cases that shaped the search wording. | Publish the extraction study as the main result, and do not test H1, because the fallback graph contains the answers. The model comparison then runs only as a labelled upper bound |
| **2** | Is the frontier run affordable? | A 20-question pilot | The projected total fits the budget and the owner approves it | Shrink the frontier subset or drop conditions |
| **3** | Can the small model use correct evidence? | About 170 development items (interval about ±8 to ±10 points) | Within 15 points of the frontier model when both get gold evidence | Change the model before adding graph features. The fine-tuned one cannot stand in, because H1 uses the untuned model |

**Checkpoint 1 will probably fail on recall.** On development cases it is 0.60 so far (see "Finding overruling links"). The fallback is a real plan and still a useful result.

## Demo

- **Check a brief.** Paste text or upload a PDF, and every Supreme Court citation in it is found and checked. It needs no language model, so it is a static page that runs entirely in the visitor's browser. The brief never leaves their computer, and hosting is free. This gives the original project's PDF feature a clear job. Details are below.
- **Ask about a case.** Shows the status, the passage that proves it, the path through the graph and the cutoff.
- **Compare.** Browse benchmark questions and see how each model answered in each condition. These answers are precomputed, so visitors cannot spend API money.

**Every "overruled" flag shows its evidence.** Overruled cases are only about 1% of decisions. Even a checker that is right 95% of the time on both kinds of case would have only about 16% of its flags correct at that rate.

**How "Check a brief" works** (`web/`, built by `python -m counselrag.demo.build`). The page loads about 700 KB of compressed data: about 34,000 decisions with their names, dates and citations, the pages that have only orders, and the list of overruled decisions. For each citation it looks up the page, compares the names party by party, and compares the year and any parallel citations. If it cannot read a name in front of a citation, it says so.

- **Overrulings** come from the official table, plus ten notices of our own in `web/notices.json`. Two correct the table (*Plessy* and *Austin*, both named elsewhere in this document). The others cover July 2020 to June 2026. Each quotes the Court. The quotes were compared with the opinions by a script when they were added, and again by the agent that reviewed the page. *Lemon* and *Sosa* are marked "abandoned", because the Court did not say "overrule".
- **One misprint in the table.** One entry gives a page where that decision does not start. The build finds such entries by name, volume and year, and lists them under the right page too. It prints how many there are, not which.
- **Licences.** Nothing on the page comes from SCDB, whose terms are non-commercial.
- **Recent volumes.** COLD Cases has almost no U.S. citations after 2014. They come from CourtListener's table, from the Court's bound volumes, and for nine decisions from the Court's own list. All 136 decisions that the Court lists for the 2018 and 2019 terms are there.
- **The list of overruled decisions stays out of this repository**, because it holds answers of the test part. A test checks that. It is published with the page only.

`python -m counselrag.demo.sample FILE` draws 2,000 opinions since 1880, always the same ones, and `node tests/web/measure.mjs FILE` checks their citations and 5,000 made-up ones of each kind:

| Test | Result |
|---|---|
| 23,102 full citations in 2,000 opinions | 93% found, 4.5% on a page with orders, 0.9% "no decision found" |
| Any warning on these, nearly all false alarms | 3.0%. The most frequent is a name that differs in one party (1.1%) |
| Found, but without a name in front that the page could read | 2.7% |
| Invented name, volume and page | 97% get a warning, 2.9% are called an order, 2 of 5,000 pass |
| Invented name on the page of a real decision | 98.6% get a warning, 0.7% are told that no name was read, 0.7% pass |
| The same with names in short form, such as "Env't Prot. Servs." | 98.9% get a warning, 0.5% are told that no name was read, 0.7% pass |
| Real name with a wrong page | 97% get a warning, 2.6% are called an order, 2 of 5,000 pass |
| Real citation with the year off by five | All get a warning |
| Real and correct citation, name in full or in short form | None and 3 of 5,000 get a warning |

The invented citations are drawn at random from real names, volumes and pages. A chatbot may invent more believable ones, so this is not a measure of how many of those would be caught. The opinions are not briefs either: their citations are more careful, and the page's data comes partly from the same source.

"Compare" is also a static site. Only "Ask about a case" needs a live model. It runs on a Hugging Face ZeroGPU Space, which supports Gradio only and gives signed-out visitors [two GPU minutes a day](https://huggingface.co/docs/hub/spaces-zerogpu). Recorded examples are the fallback. That Space cannot use the benchmark's Ollama setup, and the page says so.

## Engineering

- Python 3.12 package under `src/counselrag/` with `ingest`, `graph`, `retrieve`, `agent`, `evals` and `demo` modules.
- Tests run in GitHub Actions on a small committed fixture corpus. No test needs the full data or an API key.
- A `.gitignore` is added in step 2, before any data or keys exist locally. Secrets come from `.env`.
- **Paid API use is capped at $60 for the whole project**, enforced in the runner, which also caches every response. The pilot is capped at $3. Every paid run needs the owner's approval first.
- Each run saves the code version, data revision, prompts, model identifiers and raw outputs.
- Local models are served by Ollama, with constrained output where it is supported. Base and tuned models use the same serving setup.
- The original code is kept under the tag `v0-course-project`.

## Delivery

Each step is one pull request, reviewed separately for engineering and, where it touches evaluation, for methodology.

1. This design.
2. Project skeleton, `.gitignore`, automated checks, honest README, tag for the original code.
3. Ingest, SCDB matching and opinion text rules.
4. Answer key, controls, splits, the other question types and sealing.
5. Citation extraction and resolution.
6. Overruling extraction. **Checkpoint 1.**
7. Graph store and graph tools.
8. First public demo: "Check a brief", in the browser.
9. Text retrieval, `search_passages`, agent loop, renamed copy and benchmark harness.
10. Choice of small model and cost pilot. **Checkpoints 2 and 3.**
11. Fine-tuned small model and ready-made legal model (see [Fine-tuned models](#fine-tuned-models)).
12. Registration, then the one test run.
13. Full demo, results, dataset card and poster.

The [CS&Law 2027 poster](https://computersciencelaw.org/2027-cfp/) deadline is 9 February 2027. It accepts work in progress. After step 6 a submission would have development results only, and would say so.

## Log

Changes and slips since version 3, as rule 6 above asks.

- **2026-12-25, slip.** Early trial scripts ran the extraction rules over all opinions, including those of test decisions. They printed totals only, and nothing about test decisions was scored or used to change a rule. The program now has to be told which decisions to leave out.
- **2026-12-25, slip.** Work on the extractor began before the answer key was sealed, because the owner's review of the labels was still open. The groups were already drawn, and only development cases were scored. Until sealing, a case that is seen by accident can still move to development, but never the other way.
- **2026-12-25, change.** The extraction method in this document is new. The earlier plan was to find passages by wide wording and to let a model classify each of them.
- **2026-12-25, change to a rule.** Checkpoint 1 allows three attempts, to stop repeated tuning on the same 88 cases. That limit was not kept in spirit: while the extractor was written, scores on these cases were looked at roughly 50 times. The three attempts now count from the sealing of the key. The development score should be read as a tuned score, and only the test decisions can give a fair one.
- **2026-12-25, correction.** The first version of this section said 51 of 88, and that no change to the model could close the gap. An independent review found that names such as "Beta Co. v. Baker" were cut in half, that some rules took the wrong case from a sentence, and that the second claim was not shown. A second look found four more kinds of sentence that the rules read wrongly. Fixing those changed none of the 76 pairs. The numbers above come from the corrected program.
- **2026-12-25, exception.** To find the cause of the five wrong links described above, the author looked at the grammar of two sentences that also name a test decision. Every name and content word was blanked out, so only words such as "overruling", "and" and the punctuation were visible.
- **2026-12-25, change.** One example that was read to improve the rules named a test case, so that case moved to development. Since then the program hides such passages, and a script checks every text that was read. The script names the sealed files, so it is kept beside the key and not in this repository.
- **2026-12-26, correction.** An independent review of "Check a brief" found one overruled decision that was shown as not overruled, because the official table prints the wrong page for it, and invented names that passed unnoticed when the name was written in short form. Both are fixed, and the build and `measure.mjs` now look for such cases.
- **2026-12-26, correction.** The source gives 910 rows from before October 1956 a citation in "L. Ed. 2d", a series that did not exist yet. They now have "L. Ed.". In the graph this added 3 links to 307,292 and removed none, and 901 decisions can now be found by that citation.
- **2026-12-26, correction.** The scoring program wanted "overruled" and "overruled in part" to match exactly, although this document already said that both count as right in the main score. An independent review found the contradiction before any reported run, and the program now follows the document. The trial figures here use the corrected rule.
- **2026-12-26, change of the instructions.** `answer-2` was written after looking only at the mistakes of the `graph` condition. To make up for it, `text` got a round of its own, `answer-3`. See the choices under [Tools](#tools).
- **2026-12-26, change.** A list of decisions that was printed to check the lookup named one test case. It said nothing about overruling, but the case moves to development when the key is sealed. The script that checks such texts now stops the command instead of only reporting.
- **2026-12-26, correction.** A placeholder that hides test cases from the author had also reached the models, and made them doubt correct records. It cost `graph` at most 1 of 40 answers in the first trial and 5 of 80 in the second. The records were also reworded, which helps only `list` and `graph`, so `text` gets a round for its search output. See the choices under [Tools](#tools). `answer-4` was written after reading the mistakes of both conditions.
- **2026-12-29, correction.** A tool call that Ollama could not read was treated as a failure of the server, so `text` with Qwen3.5 4B stopped after 6 of 88 questions in the third trial. It now counts as a mistake of the model, as this document says for all other calls. The finished runs had no such error, so they stay as they are.
- **2026-12-26, change of the plan.** Fine-tuning was a fallback in case checkpoint 3 failed. At the owner's request it is now a planned, exploratory part of the comparison, together with a ready-made legal model. H1 and its test are unchanged.
- **2026-12-26, change of the plan.** Fine-tuning was a fallback in case checkpoint 3 failed. At the owner's request it is now a planned, exploratory part of the comparison, together with a ready-made legal model. H1 and its test are unchanged, but whether a model can be trained on the laptop now has a say in which one is the primary model. An independent review found gaps in the first version of the training recipe, which are closed or marked as open.

## Licence, budget and review

- **Licence:** MIT for the code and for our own test questions and labels. The SCDB-based questions are the one exception: they are generated by a script on the user's machine and never committed.
- **Budget:** paid API use is capped at $60, and the owner approves each run.
- **Legal review:** not available for this release. It is the first planned improvement.

**Still open:** registering the plan on OSF needs the owner's account.
