# Finding the evidence in a research paper

[Plan](protocol.md) · [Index](model.md) · [Sources](roster.json) · [Results](result.json) · [Independent recount](check.json) · [Code](../../../research/scientific_reading/)

A trained visual index can help a reader find a passage in a long paper. A single answer drawn from its first choice is much less reliable. On 1,005 development questions from 281 [QASPER papers](https://aclanthology.org/2021.naacl-main.365/), Match recovered a supporting field in the first five for 607 questions on rendered print. It placed a supporting field first for 262. The answer from that field matched the corresponding annotator's wording after normalization only 36 times.

## What the reader sees

We kept the publisher's field boundaries, including headings and captions. The text for 19,552 fields gives 19,590 pieces after cutting at 2,048 marks. Segments of a field compete for a single place in the list. Any piece of a credited field suffices for location credit. The print condition presents a separate image of each field or piece, and a separate image of the question, to the Region reader. The glyph condition presents the same writing as shaped cells. Both use the identities of the visible marks. The comparison starts with segmented text. It does not test the layout of the original PDFs or the content of a graph.

Among the 1,005 questions, 886 had mappable textual evidence. Print lost 95 of 19,590 regions before ranking and left 885 questions with visible evidence. All questions remain in the denominators below. Missing or unreadable answers get zero. Repeated question strings from training account for 127 development questions. The scores are development measurements. Pretraining exposure beyond the recorded checks remains possible.

## Five ways to rank the same fields

The answer reader is the same [Root network](../marked-evidence/) in every row. It sees the first ranked region alone and starts each question without a history. The index fits used evidence locations from 2,061 training questions in the original collection of 888 papers. Each fit made 2,064 updates over 24 passes, with 49,464 question visits. The models had no access to answer keys for selecting a region.

| Input | Ranker | Evidence in five | First | Exact answer | Same annotation, first and exact | Word F1 |
|---|---|---:|---:|---:|---:|---:|
| Glyphs | BM25 | 460 | 144 | 79 | 24 | .131 |
| Glyphs | Match | 609 | 263 | 87 | 40 | .158 |
| Glyphs | Joint | 566 | 231 | 85 | 24 | .152 |
| Glyphs | Predict | 574 | 222 | 75 | 19 | .145 |
| Glyphs | Displaced target | 557 | 213 | 78 | 23 | .148 |
| Print | BM25 | 462 | 141 | 74 | 21 | .126 |
| Print | Match | 607 | 262 | 82 | 36 | .152 |
| Print | Joint | 556 | 227 | 81 | 25 | .144 |
| Print | Predict | 570 | 223 | 71 | 17 | .137 |
| Print | Displaced target | 558 | 213 | 77 | 20 | .143 |

Match learns to combine 40 measurements of shared shapes, rarity, position and nearby fields. It has 4,737 learned coefficients. On print, the gain against BM25 in first-five evidence was 14.43 percentage points (95% paper bootstrap 11.49 to 17.51). On glyphs it was 14.83 points (11.91 to 17.94). On the 979 questions admitting a different prompt from the same paper, the corresponding advantage over using the other prompt was 33.71 and 34.22 points. On the 878 prompts without an exact training repeat the print comparison was 527 against 414. On the 474 questions from papers longer than 25,000 marks it was 275 against 204. The intervals use resampled papers and are unadjusted for multiple comparisons.

Requiring answer and first-place evidence from one annotation, Match gained .0314 word F1 on print (.0197 to .0439) and .0335 on glyphs (.0216 to .0459) over BM25. This qualifies Match for passage search with an optional short reply under the specified rule. The absolute joint scores of .0735 and .0776 make the passage itself important. On print, 747 of the 1,005 replies copied a passage span and 258 chose from eight fixed forms. A ranker cannot supply the synthesis missing from that output language.

## When prediction helps a ranking

Joint, Predict and the displaced control each use 407,169 inference coefficients. Predict adds a training objective inspired by [I-JEPA](https://arxiv.org/abs/2301.08243). The question projection tries to anticipate the evidence representation of a moving teacher. The pairing is supervised. On print, Predict placed evidence in the first five 1.39 percentage points more often than Joint (−0.53 to 3.39) and 1.19 points more often than its displaced-target control (−1.00 to 3.44). Both glyph comparisons also include zero. The registered predictive criterion failed.

For 483 of 841 comparable printed questions, the online vector had a larger dot product with its own teacher target than with a different target on the same paper. Even if the correct teacher representation were supplied using the annotation, 183 first-five misses would become hits and 31 hits would be lost. The resulting 722 hits among 885 are a diagnostic with extra information. The [error bound](alignment.md), [Lean proof](../../../research/formal/ArticleEvidence.lean), [kernel check](kernel.json) and [projection replay](alignment.json) separate conservative guarantees from measured changes.

## Cost and reproducibility

The [trained Match file](match.json) occupies 19,404 bytes. Its fit loop took 2.25 seconds, the measured process 7.34 seconds. These figures exclude [feature preparation](prepare.json), optics and the answer reader. On the RTX 4090 D workstation the full [print comparison](read-camera.json) including all five rankers and shared answer calls took 234.0 seconds inside the measurement loop. Typesetting took 90.7 seconds, visual capture 88.2, document features 6.2 and Match ranking 0.34. The [glyph loop](read-glyph.json) took 93.0 seconds. These are research timings on a shared workstation. [GPU and CPU ranking](order.json) gave the same complete Match order on both views of every question. The deployed ranking calculation can run on the CPU.

A missing length argument in a reused ink validator stopped the first output check. The checker now uses the verified length of the input field. Both original prediction archives were preserved and checked before any grade. The [joint seal](seal.json) and [independent score check](check.json) cover the archived replies and all 10,050 method and input rankings. Raw papers, outputs and trained files remain local.
