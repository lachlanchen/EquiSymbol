# Do hidden words teach a reader which part of a page answers a question?

[Training design](protocol.md) · [Objectives](theory.md) · [Training measurements](training.md) · [Test on other articles](confirmation.md)

A smaller reader trained on intact pages located two answers on 84 of 512 clean prints and 101 of 512 compressed prints. The earlier Grouped reader succeeded on 75 and 78 respectively. Direct improved this measure by 3.13 percentage points on average. Teaching the model to predict a missing word's representation gave no clear additional benefit. The [prespecified decision](selection.json) advances **Direct** for testing on new articles.

## Reusing the development pages

Every article carries two different questions. The first entry of each pair below uses a clean PNG, the second a reduced JPEG. Sites count correctly located answers of 1,024. Pairs count articles with both answers located of 512. Text requires the complete answer spelling. In the last column the reader gets the page without the question. The [separated-input control](execution.md) supplies the shapes in reading order and tests location without page segmentation.

| Reader | Separated | Sites | Pairs | Text | Sites after erasure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 325 | 314, 323 | 65, 71 | 287, 294 | 27, 35 |
| Interaction | 350 | 337, 336 | 73, 73 | 311, 306 | 91, 97 |
| Grouped | 368 | 347, 351 | 75, 78 | 324, 322 | 94, 94 |
| Direct | 376 | 349, 373 | 84, 101 | 327, 350 | 61, 67 |
| Next | 380 | 358, 380 | 89, 102 | 336, 358 | 71, 63 |
| Aligned | 386 | 356, 368 | 88, 99 | 333, 346 | 64, 68 |

The four collections contributed 256 questions each. On the English reviews Direct located 23 more answers across the two prints than Grouped did. On the Chinese reviews it located eight fewer. Repeated views of one article stay together in the uncertainty calculation.

| Collection | Grouped sites | Grouped text | Direct sites | Direct text | Aligned sites | Aligned text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en-news | 153, 157 | 135, 133 | 156, 168 | 137, 148 | 160, 163 | 140, 145 |
| en-reviews | 84, 86 | 79, 81 | 96, 97 | 93, 94 | 96, 97 | 93, 93 |
| zh-news | 71, 68 | 71, 68 | 65, 69 | 65, 69 | 65, 70 | 65, 70 |
| zh-reviews | 39, 40 | 39, 40 | 32, 39 | 32, 39 | 35, 38 | 35, 38 |

## What the comparisons isolate

Direct, Next and Aligned all had a single long attention layer, four traversals of 335,002 requests and the same book practice. Relative to Grouped these runs also changed the training duration, the set of updated layers and the learning objective. Only the last three runs isolate masked prediction. Next rotated the instructor's targets cyclically among the hidden positions within each example. Aligned used the corresponding position.

The table gives changes in the fraction of articles with both answers located, in percentage points. It averages prints and collections equally. Paired 95% percentile intervals use 10,000 article resamples within collection. The second column of estimates drops four possible matches to earlier training text.

| Difference | All 512 articles | Remaining 508 articles |
| --- | ---: | ---: |
| Aligned minus Direct | 0.20 [−0.98, 1.37] | 0.20 [−0.98, 1.47] |
| Aligned minus Next | −0.39 [−1.76, 0.98] | −0.39 [−1.78, 1.00] |
| Next minus Direct | 0.59 [−0.78, 1.95] | 0.59 [−0.79, 1.96] |
| Direct minus Grouped | 3.13 [0.98, 5.27] | 3.14 [0.97, 5.32] |
| Aligned minus Grouped | 3.32 [1.17, 5.47] | 3.34 [1.16, 5.51] |

The interval for Aligned includes zero against each control. Relative to Direct, Aligned required 564 more seconds and about 170 kJ more board energy during training. Its auxiliary predictor and language instructor are absent at inference. Each of the three readers has 20,378,074 parameters including the camera and pen, a factor of 104.4 in count relative to Qwen3-VL-2B. The ordinary development pipeline achieved pass-time ratios of 10.88 and 10.07 for Direct. The weakest clean-print lower bound on spelling was −6.64 points, outside the three-point allowance. The [separate timed experiment](fresh.md) measures the faster runtime on different pages.

## What survived from drawing practice

Direct restored 43,901 of 110,525 hidden signs and 18,116 of 18,403 visible signs in the [drawing check](drawing.json). Entries below give gains and losses against Shared followed by net percentage points. A letter reproduced at a supplied position does not establish an answer to a question.

| Reader | Hidden | Visible |
| --- | ---: | ---: |
| Direct | 4030 / 5983 (−1.77) | 50 / 24 (0.14) |
| Next | 4125 / 6516 (−2.16) | 46 / 31 (0.08) |
| Aligned | 4297 / 6424 (−1.92) | 49 / 33 (0.09) |

Next lost more than the permitted two points on hidden signs. Direct and Aligned retained both minimum scores. The [aggregate results](result.json) bind the [original releases](freeze.json), all model and view comparisons, and the paired resamples. Individual pages, weights and replies stay private.
