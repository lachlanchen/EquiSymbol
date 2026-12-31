# Do the replies follow the question?

Training on one-step Chinese arithmetic taught the reader to change its calculation with the question. The gain stopped at a sharp boundary. On pictures, the Result model answered both questions on **44 of 64** pairs asking for two calculations. It answered both on **none of the 320** pairs asking for one or two directly stated quantities. Calculation scored **42** and **zero** respectively.

[Plan](protocol.md) · [Models and training](../reading-quantities/) · [Code](../../../research/variable_questions/) · [Source files](https://github.com/yangzhch6/UnbiasedMWP/tree/28d495815776a30c60bbd14785f9514832061bb4/data)

## Two questions on one page

[Yang et al.](https://aclanthology.org/2022.findings-naacl.104/) supply different questions about the same quantities. We kept the same page for both questions and required distinct numerical answers. The [source screen](panel.json) started with 17,726 items. We could evaluate 8,651 under the fixed numerical grammar, with 2,184 contexts supporting a change of question. We retained one pair per pattern, then the first 384 by hash out of 2,150. We never trained on this collection.

| Input | Pairs | Original | Result | Calculation |
| --- | ---: | ---: | ---: | ---: |
| pictured all | 384 | 22/2/0/27 | 210/44/0/182 | 206/42/0/163 |
| pictured calculation | 64 | 4/0/0/14 | 103/44/0/2 | 102/42/0/4 |
| pictured mixed | 142 | 6/0/0/13 | 98/0/0/72 | 96/0/0/60 |
| pictured retrieval | 178 | 12/2/0/0 | 9/0/0/108 | 8/0/0/99 |
| typed all | 384 | 18/1/0/26 | 205/43/0/189 | 203/43/0/177 |
| typed calculation | 64 | 2/0/0/14 | 100/42/0/3 | 101/43/0/4 |
| typed mixed | 142 | 5/0/0/12 | 97/1/0/72 | 94/0/0/65 |
| typed retrieval | 178 | 11/1/0/0 | 8/0/0/114 | 8/0/0/108 |

The four counts are correct individual answers / both right / both in the wrong order / identical nonempty reply packets. The first counts twice as many attempts as each other column. A repeated answer cannot solve both questions. The two pair scores check only the numbers and their order. Calculation pairs require two arithmetic results. Mixed pairs have one directly stated quantity. Questions and pages in the pictured rows are separate typeset images.

| Input | Both right | Gains | Losses | Point difference (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| pictured | Calculation − Reversed | 42 | 0 | 10.94 [7.81, 14.06] |
| pictured | Calculation − Result | 0 | 2 | -0.52 [-1.30, 0.00] |
| pictured | Calculation − Original | 42 | 2 | 10.42 [7.29, 13.80] |
| pictured | Result − Reversed | 44 | 0 | 11.46 [8.33, 14.84] |
| pictured | Result − Original | 44 | 2 | 10.94 [7.81, 14.32] |
| pictured | Original − Reversed | 2 | 0 | 0.52 [0.00, 1.30] |
| typed | Calculation − Reversed | 43 | 0 | 11.20 [8.07, 14.32] |
| typed | Calculation − Result | 4 | 4 | 0.00 [-1.56, 1.56] |
| typed | Calculation − Original | 43 | 1 | 10.94 [7.81, 14.32] |
| typed | Result − Reversed | 43 | 0 | 11.20 [8.07, 14.32] |
| typed | Result − Original | 43 | 1 | 10.94 [7.81, 14.32] |
| typed | Original − Reversed | 1 | 0 | 0.26 [0.00, 0.78] |

Each interval uses 10,000 paired draws of the page patterns. Reversed means comparing against the other question’s reference on that same page. The actual answers stay fixed.

For calculation pairs, we found two repeated nonempty replies with Result and four with Calculation. On 178 pairs with both quantities stated in the text, Result gave the same nonempty answer to both questions 108 times and Calculation 99 times. A matching value alone does not tell us how a reader found it. Exact output is demanding. A quotation with a correct digit string and an extra unit character fails.

## Transfer to an earlier collection

We also evaluated exercises from the original training split of [Math23K](https://aclanthology.org/D17-1088/), held out from this reader. The exercise, context and number-pattern exclusions and the one-operation grammar left 27 of 22,162 examples in 26 passage patterns. Only 10 had a subtraction. The threshold of 64 patterns, with 12 per operation, was missed. No official test score is implied.

| Exercise | Cases | First two | Original | Result | Calculation | Values read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Math23K pictures | 27 | 6 | 0/0 | 21/21 | 23/23 | 27 |
| Math23K typed | 27 | 6 | 0/0 | 21/21 | 23/23 | 27 |
| Math23K other page | 27 | 0 | 0/0 | 1/0 | 1/0 | 0 |
| Math23K sums | 16 | 0 | 0/0 | 13/13 | 15/15 | 16 |
| Math23K differences | 11 | 6 | 0/0 | 8/8 | 8/8 | 11 |

Each model cell shows correct number / correct number with matching calculation. First two uses the first two observed quantities and the single training-majority operation. Values read counts lists matching the original values in order. Sums and differences refer to intact images. We resampled by passage pattern.

| Comparison | Correct number (95% interval) | Supported (95% interval) |
| --- | ---: | ---: |
| Calculation − Exchanged | 81.48 [65.38, 96.15] | 85.19 [70.37, 96.43] |
| Calculation − Result | 7.41 [0.00, 18.52] | 7.41 [0.00, 18.52] |
| Calculation − Original | 85.19 [70.37, 96.43] | 85.19 [70.37, 96.43] |
| Result − Exchanged | 74.07 [57.14, 89.29] | 77.78 [61.54, 92.59] |
| Result − Original | 77.78 [61.54, 92.59] | 77.78 [61.54, 92.59] |
| Original − Exchanged | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

The starting model missed every one of these 27 questions. Calculation gave 15 of 16 sums and eight of 11 differences correctly. On exchanging pages it gave one coincidentally right number and no matching calculations. The two gains over Result leave the lower interval endpoint at zero.

**Decision.** Keep both fitted states for research. Neither exercise panel supports the planned release. The paired test also exposes a practical problem with treating every page of quantities as a calculation. A reader must still be able to answer a question about a number already present on the page.

We graded 4,851 replies after the [joint output seal](freeze.json). The [recount](check.json) reconstructed credits and all 24 paired intervals. Raw text, labels and page images remain private. Scores refer only to these [fixed readers](read.json) and the [declared subsets](result.json).

## Asking for the stated number

A [new reader trained on masked clauses](../return-value/) answered both questions correctly on 121 of 192 previously unused mixed pairs. The two arithmetic controls still scored zero on this group. The new study preserves these earlier results.
