# Two new Chinese questions on one passage

We froze the reader selected on [novel passages](../whole-passage/) and applied it to [C³](https://arxiv.org/abs/1904.09679v3). We removed every choice. Exact extraction from a page is a different problem from choosing between supplied options. Results here cannot be placed on the original multiple choice leaderboard.

The [public data release](https://github.com/nlpdata/c3/tree/1f41682ebb684d63afe7c583c8f38e137fc8a826) contains 3,892 test questions on 2,672 documents. We found two suitable questions on each of 93 documents, including 26 dialogues and 67 mixed documents. Each answer had to appear in the passage, with disjoint occurrences for the two answers. We screened out repeated pages and questions, long shared strings and references to choices. These checks select for short, visible answers. They cannot rule out exposure during pretraining.

On each document, we gave two readers the two questions in two typefaces. Plane also saw both questions with the question or passage erased. The language backbone took the original words directly for a separate comparison. Each question started with an empty answer. The primary outcome requires four exact, readable, naturally terminated replies on the same document. We ignored whitespace alone.

| Input | Exact answers / 186 | Both answers / 93 | Both answers in both prints / 93 |
| --- | ---: | ---: | ---: |
| Original, grid | 59 | 7 | 6 |
| Original, proportional | 60 | 9 | 6 |
| Plane, grid | 94 | 22 | 18 |
| Plane, proportional | 96 | 23 | 18 |
| Original, typed text | 68 | 11 | — |

**The full [transfer rule](protocol.md) failed by one passage.** Both questions had to be correct in proportional type on at least a quarter of the passages. That required 24. We observed 23. There was a gain on the primary four-answer comparison. Plane gained 13 documents and lost one. The difference was +12.9 percentage points (95% interval +5.4 to +20.4). Dialogues went from 0 to 6 of 26 and mixed texts from 6 to 12 of 67. Against typed text, the two-answer gain in proportional type was +12.9 points (+4.3 to +22.6). Intervals resample 93 documents together with all their readings 10,000 times.

When we erased the question on Plane, exact answers fell from 94 to 0 in the grid and from 96 to 4 in proportional print. Erasing the passage yielded 1 in each typeface. No erased condition got a pair. One intact page in each print elicited the same nonempty reply to both questions. That happened on 70 and 72 pages with the question erased.

The 1,674 responses took a single 24 GiB RTX 4090 D run of 1,322 seconds including loading and recording. Peak allocated device memory was 16.94 GiB. Summed recorded times for 186 proportional readings were 164.30 seconds for the original model, 138.14 for Plane and 56.94 for direct text. The visual route carries real costs. Use the direct-text control when comparing latency on text already available as characters.

[Selection](reservation.json) · [Independent selection](reproduction.json) · [Run](reading.json) · [Output checks](sealed.json) · [Full counts](result.json) · [Independent recount](recount.json) · [Methods and code](../../../research/unseen_exams/)

The receipts give file digests and aggregate results. The original questions, pages, keys and individual responses remain local.
