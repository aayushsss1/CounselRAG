# How to read the passages

These are the instructions given to every reader who checks the answer key. Two readers work through each packet without seeing each other's answers.

Each item names an **earlier case** and shows up to four passages from later Supreme Court opinions. The question is always the same:

> Do these passages show that the Supreme Court overruled the earlier case?

Judge **only from the passages**. Do not use what you remember about a case, and do not look anything up. Some of these cases were overruled and some were not, in no particular order.

## Answers

| Answer | When to use it |
|---|---|
| `overruled` | The Court says it overrules the earlier case, or a later opinion states as fact that the Court overruled it. |
| `overruled_in_part` | The same, but only for part of the earlier case ("to the extent that", "in that respect", "insofar as"). |
| `rejected_without_saying_so` | The Court clearly refuses to follow the earlier case or its rule any longer, without the word "overrule" or a plain equivalent. |
| `not_overruled` | The passages cite, discuss, distinguish, limit, criticise or follow the earlier case, or refuse to overrule it. Simply citing it as good authority is enough. |
| `cannot_tell` | The passages do not settle it. This is a good answer when it is true. |

## Take care

- **Who is speaking.** Each passage is labelled. A dissent or concurrence that wants to overrule a case has not overruled it. A dissent that complains "the Court today overrules X" is evidence, but weaker than the Court's own words.
- **Which case.** Passages often mention several cases. Make sure the overruling is of the *earlier case named in the item*.
- **Which court.** "Overruled" can describe what a lower court did, or a ruling on a motion or objection. Neither counts.
- **Subject.** If the Court says that a *different* case was overruled by the earlier case, the answer is `not_overruled`.

## What to write

One JSON object per line, one line per item, in the order of the packet:

```json
{"item": "0123", "answer": "overruled", "passage": "B", "quote": "that decision is hereby overruled", "by": "Fay v. Noia"}
```

- `passage`: the letter of the passage that decided it, or `""`.
- `quote`: the words that decided it, copied **exactly**, at most 40 words. Required except for `cannot_tell`. A program checks that the quote is in the passage.
- `by`: the overruling case as far as the passages tell, or `""`.
