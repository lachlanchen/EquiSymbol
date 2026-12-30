# A reader can save a second set of weights and still pick the wrong one

A small classifier learned whether to read a page as a conversation or as a request for a quotation. Errors clustered in one domain. In the CoQA conversations the classifier chose the intended reader for 6,590 of 7,907 successful inputs. Of the 1,317 wrong choices, 1,240 came from the Wikipedia portion. On QuAC, a different collection of questions about Wikipedia, it chose the conversation reader for 653 of 1,244 questions.

[Design](protocol.md) · [Training](learning.md) · [Output checks](seal.json) · [Scores and decisions](result.json) · [Independent verification](check.json) · [Memory argument](memory.md) · [Path calculation](switch.json)

## Selection from ink

The 529,953 parameters used six passes of 256,493 lessons from two training sources, 16,158 optimizer updates in all. They learned source labels from ordered groups of mark classes. The classes describe shapes on the page and in the current question. On 13,490 questions from pages withheld from classifier training the classifier made 56 errors. This check sampled the same sources. On the three development collections the match with the collection rule was 8,333 of 10,379 turns, compared with 7,983 for always predicting conversation. The latter knows nothing about a document and gives the wrong instruction on two of the three collections. The 76 failed turns stayed in every CoQA denominator.

Each question runs one expensive attention pass. Starting with a new page resets the cumulative score. A positive score selects Motion, using earlier locations on consecutive Motion turns. Otherwise Joint tries to quote the document or declines. The displaced comparison replaces just the sequence of classification scores with one from a different document. The reader still sees the original question and paper.

| Collection | Turns | Joint | Motion | Tagged | Shared | Full | Packed | Packed with displaced scores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QuAC | 1,244 | 49.52 | 24.15 | 41.48 | 41.97 | 36.64 | 36.46 | 29.76 |
| CJRC | 1,152 | 71.75 | 64.36 | 71.41 | 71.20 | 71.75 | 71.75 | 71.75 |
| CoQA | 7,983 | 29.74 | 75.89 | 54.06 | 54.04 | 68.15 | 68.12 | 63.39 |

The numbers are F1 points. The equal-collection mean for Packed gained 3.04 points over Shared (paired 95% interval 1.69 to 4.39), 3.12 over Tagged (1.79 to 4.46) and 3.81 over displacing its scores (2.56 to 5.14). It lost 6.94 points (−7.96 to −5.97) against fixing the reader by collection. The limits use 10,000 paired resamples of article titles, case headings or stories. The sources are previously studied development sets. English QuAC refusal recall was 67/175. The retention and absolute criteria failed, so neither version is recommended for automatic use.

For JPEG print Packed scored 37.09 and 71.85 on QuAC and CJRC. Replacing the document itself gave 9.27 and 25.48. On the archived 400 pictured conversational questions Full and Packed scored 50.40 and 50.57. The [independent count](check.json) verified 72,658 observations and 28,741 previously recorded rows, with a maximum interval discrepancy below 2.1 × 10⁻¹⁵. The [correction](correction.md) preserves the initial origin count and explains the one change. The repeat compared every question score, joint table and decision to the first ledger.

## What storage buys

Joint occupies 91,905,604 bytes. A separate Motion file would require another 93,721,828. A [blockwise difference](pack.json) from Joint plus a decision model require 19,067,652 + 2,122,076 bytes, just 22.6% of that increment. Each block contains up to 64 coordinates rounded to one of 15 signed codes. Vectors and small arrays retain their precision. Across all three collections packing changed 52 decisions, 50 display packets and 51 underlying strips. The average F1 difference was −0.07 point (−0.15 to −0.01). Each lower limit exceeded the required −1 point. The cost is two decoded models in memory. They have as many adjustable coordinates as before.

| Work per run | Full, s | Packed, s |
|---|---:|---:|
| Two retrieval collections | 44.84 | 43.27 |
| Conversations | 133.06 | 132.32 |
| JPEG print | 44.78 | 44.61 |
| Other document | 39.65 | 39.92 |
| Pictured questions | 13.06 | 12.91 |

The table includes capture and the measured answer calls on one RTX 4090 D. Medians per turn were 16.21 and 16.09 ms for the two original retrieval collections and 15.58 and 15.64 ms for the conversation. Peak device allocation was 467,367,424 bytes for both. Whole-job costs were 839.3 seconds and 90.78 kJ for [Full](read-full.json) versus 484.0 seconds and 52.15 kJ for [Packed](read-packed.json). Only Full ran both additional fixed controls. These totals include archiving and measure unequal work. Board energy covers the entire device during each interval.

## What a perfect switch could buy

The previous mode changes one location correction. This gives an exact two-state recursion for the best total F1 given the answers. The best compatible paths would score 55.53, 82.88 and 78.21 on QuAC, CJRC and CoQA. Taking the best of three local replies independently gives 55.92, 82.88 and 78.71. This looser calculation can borrow a previous state incompatible with the answer it already chose. Neither calculation is a live predictor. Entering Motion cost only 0.054, 0 and 0.011 point relative to uninterrupted location memory on the selected turns. The large losses came principally from the choice of reader.

The replay matched all 41,212 admitted answer pairs in choice, location, stop and both glyph streams. The [numerical check](precision.md) found 3,926 probabilities beyond the original tight tolerance, with largest absolute gap 6.02 × 10⁻⁷. Each gap fit the bound from its own archived scores. The first [warmup](warmup.md) and two unsuccessful calculation attempts are retained. No output was rescored to improve it. The private archives include the questions, their pixels and the reply histories.

[Next test](../question-policy/protocol.md) removes the page from the classifier while retaining it for answering.
