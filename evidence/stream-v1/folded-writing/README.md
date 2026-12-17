# How well can a recurrent visual writer translate news?

[Model and question](protocol.md) · [Training](fit.md) · [WMT19 selection](news.md) · [Responses](outputs/freeze.json) · [Translation scores](translation/wmt19.json) · [Reading](reading.json) · [Other skills](retention.json) · [Decision](decision.json)

A writer that alternates two sets of matrices through eight causal layers scored **0.1254** on 2,602 screened news sentences. Its gain over the earlier contextual writer was 0.0022 (95% interval −0.0033 to 0.0077). The larger visual writer scored 0.2729. The recurrent writer fits within 1% of the parameter count of the local Qwen3-VL-2B-Instruct reference. Its English and Chinese translations missed the required completion rate. We retain the previous programs.

## Translating from a stream of pictures

We trained Folded for 165,707 updates on one RTX 4090 D. The visual reader also supplies the writer’s interpretation of the page. Each writing layer keeps its own history, even when it uses the same matrix as an earlier layer. The decoder can put a new mark on a page, copy visible ink or emit a control such as a stop. It receives the visible result of its previous decision. Only after generation does a spelling layer interpret the pictures. No Qwen call participated in this comparison.

We recorded all 35,394 outputs before scoring. On [WMT19](news.json), we retained 971 requests for English translations from 157 documents and 1,631 for Chinese translations from 123 documents. The score is mean sentence chrF₂ on a scale of zero to one. An unfinished translation scores zero. We weight directions equally and resample entire documents within direction 10,000 times. This differs from an official system ranking on the full test set.

| Writer | English | Ended /971 | Chinese | Ended /1,631 | Mean | Mismatched |
|:--|--:|--:|--:|--:|--:|--:|
| Shared | 0.3792 | 883 | 0.1666 | 1,601 | 0.2729 | 0.0990 |
| Guided | 0.1513 | 640 | 0.0528 | 1,526 | 0.1020 | 0.0669 |
| Shape | 0.1895 | 751 | 0.0550 | 1,561 | 0.1222 | 0.0792 |
| Context | 0.1920 | 760 | 0.0546 | 1,550 | 0.1233 | 0.0798 |
| Folded | 0.1895 | 643 | 0.0614 | 1,447 | 0.1254 | 0.0703 |

Mismatched assigns each translation the next reference from a different article in the same direction. Folded gained 0.0551 over this control (0.0512 to 0.0589). It exceeded Guided by 0.0234 (0.0180 to 0.0288) but the intervals against Shape and Context included zero. It trailed Shared by 0.1474 (0.1395 to 0.1556). No writer reproduced an entire reference exactly. Similarity to a reference cannot establish factual accuracy.

**Repetition and stopping.** Folded reached the 192-decision limit on 328 English and 184 Chinese translations. Of those, 228 and 175 ended with three identical runs of 4 to 32 pictures. This criterion compares the actual final pixels, including dimensions. It can pick up legitimate repetition. Shared showed this pattern on 37 of 88 and 29 of 30 unfinished replies. Giving recurrent generation a larger budget alone would leave the repeated patterns unexplained.

## The same writers on earlier translation panels

Entries give the score and number of valid endings. The first two panels use OPUS and FLORES. The last is a separate OPUS panel used [earlier](../context-writing/) with the three compact controls. The two directions of a pair stay together when resampling.

| Writer | [2,048 requests](translation/translations.json) | [448 requests](translation/additional.json) | [512 requests](translation/fresh.json) |
|:--|--:|--:|--:|
| Shared | 0.3047 · 1,907 | 0.3149 · 416 | — |
| Address | 0.2458 · 1,827 | 0.2530 · 405 | — |
| Guided | 0.1015 · 1,555 | 0.1011 · 350 | 0.1253 · 427 |
| Shape | 0.1221 · 1,668 | 0.1219 · 374 | 0.1539 · 464 |
| Context | 0.1232 · 1,685 | 0.1208 · 378 | 0.1548 · 473 |
| Folded | 0.1262 · 1,536 | 0.1411 · 358 | 0.1649 · 437 |

Folded minus Context was 0.0030 (−0.0024 to 0.0083) on the largest panel, 0.0202 (0.0093 to 0.0308) on the 448 requests and 0.0101 (−0.0010 to 0.0212) on the separate 512. Folded did not meet the English completion threshold in any of the groups.

## Counting the cost of not finishing

Each entry below is the contribution of that set of sentences to the difference in scores. The [four-way partition](endings.json) divides by the full direction count, including failures. We average the two directional contributions. Totals precede rounding. WMT19 has different numbers in the two directions, so its unweighted sentence mean would answer a different question. When neither finishes the contribution is zero.

| WMT19 comparison | Both finished | Folded only | Other only | Total |
|:--|--:|--:|--:|--:|
| Folded minus Context | +0.01598 | +0.01321 | −0.02703 | +0.00217 |
| Folded minus Shared | −0.08586 | +0.00500 | −0.06659 | −0.14744 |

Of the 2,602 sentences, Folded and Shared both finished 2,031. Those sentences accounted for 58% of the overall difference, despite no penalty for unfinished replies in this subset. Conditioning on the joint outcome is descriptive. This calculation cannot predict the effect of a forced stop. The [next architecture](../tied-writing/) keeps all eight distinct writing layers and shares their weights with reading.

## Free answers from pages

The same writer answered without given alternatives, under the [earlier protocol](../context-writing/protocol.md). Each of four collections contributed 128 articles, two questions per article. The body of the question was blanked in the erasure comparison. Columns headed EN and ZH give complete normalized matches with a natural stop out of 256. Both counts articles with two correct replies out of 512. Stops counts natural endings out of 1,024.

| Writer | Input | EN news | EN reviews | ZH news | ZH reviews | Correct | Both | Stops |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Context | Original marks | 141 | 57 | 17 | 10 | 225 | 52 | 946 |
| Context | Erased question | 1 | 0 | 8 | 3 | 12 | 0 | 412 |
| Context | PNG | 101 | 33 | 18 | 11 | 163 | 27 | 940 |
| Context | JPEG | 108 | 41 | 18 | 13 | 180 | 29 | 959 |
| Folded | Original marks | 177 | 95 | 26 | 16 | 314 | 89 | 1009 |
| Folded | Erased question | 18 | 5 | 12 | 2 | 37 | 0 | 916 |
| Folded | PNG | 129 | 62 | 38 | 16 | 245 | 47 | 1017 |
| Folded | JPEG | 134 | 71 | 30 | 8 | 243 | 50 | 1010 |

On original marks Folded gained 130 answers and lost 41 relative to Context. The difference was 8.69 percentage points (6.25 to 11.13). Image gains were 8.01 points (5.76 to 10.26) on clean pages and 6.15 points (3.91 to 8.30) on compressed pages. The latter included a loss of five answers on Chinese reviews. We resampled whole articles within collections for 10,000 draws. Removing four documents with pretraining matches gave gains of 8.86, 8.18 and 6.21 points. These are repeated comparisons on the same articles, with one training run per method.

The free writer could copy or draw and had 48 decisions per reply. The [Joint interval reader](../visual-reading/) using the same reader weights and its own selection rule had previously given 325, 314 and 323 exact answers. Reusing the same trunk does not make writing and interval selection equivalent.

## Other language tasks

Each row counts successes under its [existing criterion](../context-writing/protocol.md). The four illustration rows include the requested entry and pictures. The final two rows count exact answers across the original and exchanged placements of unfamiliar pictures. Some tests share articles.

| Task | Count | Shared | Guided | Context | Folded |
|:--|--:|--:|--:|--:|--:|
| Numbers, English | 640 | 251 | 0 | 2 | 2 |
| Numbers, Chinese | 640 | 45 | 0 | 0 | 2 |
| MGSM, English | 250 | 8 | 3 | 8 | 3 |
| MGSM, Chinese | 250 | 1 | 2 | 0 | 2 |
| XQuAD, English | 1190 | 756 | 551 | 538 | 644 |
| XQuAD, Chinese | 1190 | 346 | 192 | 206 | 362 |
| MLQA, English | 512 | 311 | 199 | 205 | 249 |
| MLQA, Chinese | 512 | 91 | 39 | 35 | 74 |
| Illustrated entry | 1024 | 567 | 477 | 457 | 477 |
| Reversed request | 1024 | 562 | 480 | 465 | 474 |
| Substituted drawings | 1024 | 572 | 477 | 459 | 456 |
| Lookup | 1024 | 3 | 83 | 56 | 103 |
| New drawings, English | 464 | 304 | 126 | 185 | 168 |
| New drawings, Chinese | 256 | 24 | 2 | 1 | 10 |

Folded gained on all four ordinary question panels relative to Context, with the largest change on Chinese XQuAD, from 206 to 362 of 1,190. It also recovered more complete book lookups. It lost 17 of 464 English cases involving new pictures on net, more than the two-point allowance. Relative to Guided, the substituted illustration condition fell from 477 to 456 of 1,024. Neither comparison passed all 14 checks. Folded answered just four of 1,280 number questions.

Training and program costs are recorded in the [full run](fit.json) and [separate inference receipts](outputs/). Timing a completed answer is distinct from counting parameters. The model uses 21,256,994 learned scalars including its camera and spelling weights. It also needs the glyph palette, fixed keys and working storage. The 100.09 ratio to a 2,127,532,032-parameter model is a size ratio alone.

On WMT19 the [Folded response pass](outputs/folded.json) took 89.60 s against 70.18 s for [Shared](outputs/shared.json). The board counter advanced by 10.53 and 8.26 kJ. These are single batched measurements for the whole set with different generated lengths. They include prompt and record handling during the task and exclude restoration and scoring. Folded saved parameter storage but took longer in this comparison. Its learned parameters occupied 85,027,976 bytes and its stored visual measurements occupied another 73,503,584 bytes. Other buffers, the glyph inventory and working memory contribute additional costs.
