# Finding a pictured page and answering from it

For a person opening a long document the first question is *where to read*. Here a reader searches with the shapes of a question, including several possible readings of each mark. On 512 new photographed Chinese questions it ranked the intended photograph first **485 times**. In the first 256 requests, 245 found the right page but only **41** also gave a complete answer matching the reference. Improving search alone could rescue at most 11 of the remaining 215 failures at this operating point.

## What the reader learns

The [photographic reader](../document-eye/) proposes up to five optical matches for each printed position. The directory stores the resulting weights, including uncertainty, in reading order. An ordered match can span two or three marks, with one intervening mark allowed at either step. A question visits only postings for the directions its pictured characters propose. The [mathematical note](matches.md) derives the sparse computation and a local error bound for rounding the weights. It does not guarantee the final ranking. Document frequency, page length and learned features affect that choice.

A [fit on 11,105 questions](fit.json) used the intended photograph as supervision among 128 candidates at a time. The 11,073 distinct training photos came from the [DuReader_vis](https://aclanthology.org/2022.findings-acl.105/) training split. The underlying reader, with 81,932,350 parameters, stayed fixed. The search head fits 21 scalar coefficients. Two separate nine-coefficient fits remove either the uncertain channels or the sequence channels. The two simpler fixed scores use hard optical assignments with length and frequency weighting. The previous [8B patch voter](../page-search/) is a separate visual baseline.

## Searching among 512 photographs

The [protocol](protocol.md) fixes a new set of 512 distinct questions and images after the first [256](../reading-glance/). The [roster](roster.json) excludes matching queries, pictures and addresses as specified there. A question is printed before retrieval. Only the pixels and their order reach the search code. The target is the publisher's address, even when another page might be helpful. These are development questions. Prior exposure of the foundation model is unknown.

| Search | First | First five | First ten | Mean reciprocal rank |
|---|---:|---:|---:|---:|
| Ordered and uncertain | 485 | 503 | 506 | .9636 |
| Hard decisions, refitted | 480 | 503 | 508 | .9585 |
| Individual marks, refitted | 451 | 485 | 500 | .9130 |
| Fixed single marks and pairs | 474 | 503 | 504 | .9493 |
| Fixed single marks | 431 | 475 | 486 | .8812 |
| Earlier patch voter | 134 | 214 | 245 | .3396 |
| Next question, full search | 0 | 6 | 11 | .0120 |

At rank one, retaining uncertain evidence gained five and lost zero relative to the hard refit. This is a small margin of 0.98 percentage points with a paired 95% interval of 0.20 to 1.95 points. The hard refit located two more pages within ten. Adding order to the individual-mark fit gained 41 and lost seven at rank one, a difference of 6.64 points [4.10, 9.38]. These are individual percentile intervals over 10,000 resamples of questions, conditional on this collection. [All rankings](retrieval.json) were fixed before scoring.

## Reading the first 256 questions

A single local [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) writer with the frozen [Ink adaptation](../ink-prediction/) read the pictured question and the selected page. Wide uses up to 2,560 visual positions for the page. Guided uses up to 896 for a composite of magnified lines selected by the small reader. The last three rows supply a page without searching. Identical physical requests within one question share a generation. The 1,536 conditions required 978 actual calls.

| Page and view | Right page | Exact answer | Both | Literal answer | Ordered F1 | Caps | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full search, wide | 245 | 41 | 41 | 35 | .388 | 9 | 2.74 |
| Fixed single marks and pairs, wide | 237 | 38 | 37 | 32 | .376 | 9 | 2.75 |
| Earlier patch voter, wide | 65 | 10 | 9 | 10 | .170 | 5 | 2.21 |
| Intended, wide | 256 | 44 | 44 | 38 | .407 | 9 | 2.72 |
| Intended, guided | 256 | 55 | 55 | 46 | .431 | 4 | 1.85 |
| Next question’s page, wide | 0 | 4 | 0 | 4 | .092 | 0 | 2.37 |

Exact answers must terminate naturally and match a nonempty reference after normalization. Literal credit requires the original wording. F1 uses twice the longest common subsequence length divided by total normalized length. A cap earns zero. The [paired comparison](result.json) gives four gains and no losses for joint success against the fixed pairs score [0.39, 3.13 percentage points], and 32 gains and no losses against the patch voter [8.59, 16.80]. Four answers matched even on the wrong page. Counting the page as well as the answer protects against this error.

On the intended page the guided view gained 17 normalized answers and lost six [0.78, 7.82 percentage points]. Its F1 difference of .024 has an interval spanning zero [−.007, .054]. The [first panel](../reading-glance/) also favored magnification for complete answers. A visible character match is a weak reason to trust a response. Even when the [shape alignment](../reading-trace/) linked every required mark, 97 of 122 such wide replies from the full search missed the normalized answer.

## Cost and replay

| Single RTX 4090 D, one CPU thread | [Native directory](search.json) | [Earlier patch voter](patch.json) |
|---|---:|---:|
| Load, s | 1.67 | 69.49 |
| Process 512 page pictures, s | 107.70 | 110.20 |
| Directory, bytes | 12,181,540 | 1,994,664 |
| Median warm query with question image, ms | 5.33 | 49.31 |
| 95th percentile, ms | 38.37 | 65.43 |
| Peak allocated GPU memory, GB | 1.46 | 17.94 |
| Peak resident memory, GiB | 2.26 | 6.67 |
| Board energy during stage, kJ | 14.75 | 22.50 |

The new directory stores 3,036,972 postings over 950,067 marks. One source reached the mark limit. Building the inverted lists took another .49 s. A faster query costs more storage. Memory and board readings cover whole stages with their verification work. They should not be interpreted as energy per query.

Mean answer times above add the measured search time, where applicable, to the corresponding page read, answer and export. They exclude building the directory and loading the models. The [joint writer run](write.json) took 2,287 s, including 64.4 s of loading, peaked at 19.10 GB of allocated device memory and used 387 kJ at the board. The writer stack alone reports 8,825,805,226 parameters. There is no 100-fold system speed claim.

The [retrieval replay](seal.json) rebuilt all 512 pages and compact rankings and checked nine earlier patch rankings. The [answer replay](gate.json) reconstructed 11,754 decisions and 15,202 glyphs before the answer key was read. An [independent recount](recount.json) recovered all 3,584 page rankings, 1,536 response scores and 54 intervals. The [implementation](../../../research/reading_library/) keeps the photographs, keys and responses private. [Whole books](application.md) present a different problem. Within a reference book many pages share the same headings and vocabulary.
