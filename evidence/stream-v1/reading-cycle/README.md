# Can a student learn more from two orders of the same page?

**On 1,389 screened Chinese logic questions, the compact reader went from 374 to 584 correct in both printings. Training on the labels alone reached 579.** Cycle gained 362 answers and lost 152 against the previous reader, Transfer. Labels alone improved on Transfer by 14.76 percentage points (95% interval 11.59 to 17.85). Against the aligned average, Mean, it gained 18 and lost 17. The paired comparisons leave the extra benefit of the teacher and the position correction uncertain. Cycle also missed the retention requirement on novels. The interval included a loss larger than the three percentage points allowed in advance. Transfer remains the ordinary reader.

We counted a question as correct only when the reader selected the right alternative and returned its original marks in both fixed and proportional print. Each reader stores 85.84 million numbers, including fixed buffers. A learned optical encoder supplies visual features to an adapted Chinese PERT reader. Only the two students trained on soft targets need teacher scores during training. None of the four readers calls a teacher at inference. The output can quote a passage or pick an entire printed alternative. This operation cannot write a new explanation.

[Design](protocol.md) · [Why the rotation works](theory.md) · [Nine Lean results](proof.json) · [Code](../../../research/reading_cycle/) · [Try the model](../../../docs/leaf.md)

## What moved when the content moved?

| Reader | Both prints | Rate | Without question | Without passage | Reversed | Choices changed after reversal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transfer | 374 | 26.93% | 356 | 314 | 374 | 0 / 2767 |
| Labels | 579 | 41.68% | 499 | 446 | 579 | 0 / 2767 |
| Mean | 583 | 41.97% | 510 | 462 | 583 | 0 / 2767 |
| Cycle | 584 | 42.04% | 511 | 461 | 584 | 0 / 2767 |

The four question counts per reader use the same 1,389 [Chinese LogiQA 2.0](https://github.com/csitfun/LogiQA2.0_Chinese/tree/6b85c9fc3e9de92c6f158e41b292337ef8a70ad9) passages. In the controls we hid the corresponding visual positions as attention keys throughout the language network. The original lengths and geometry remain available. Reversal counts changes of option identity on individual prints with two completed reads. On 11 of 2,778 original test printings, the eye lost a line. Those questions remain in the denominator. Each alternative attends separately to the question and passage. The reader has no learned letter score. A stable choice by itself says little about comprehension.

| Cycle compared with | Gains | Losses | Difference (points) | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Transfer | 362 | 152 | 15.12 | 11.95 to 18.21 |
| Labels | 70 | 65 | 0.36 | −1.30 to 2.09 |
| Mean | 18 | 17 | 0.07 | −0.72 to 0.86 |
| Cycle without the question | 193 | 120 | 5.26 | 2.74 to 7.70 |
| Cycle without the passage | 254 | 131 | 8.86 | 6.12 to 11.59 |

Intervals are unadjusted paired percentiles over 10,000 whole-passage draws. To pass, Cycle had to reach 35% on at least 500 test items, change at most 1% of its decisions under reversal, beat Transfer, Labels and both erasures with strictly positive lower limits, and retain all three earlier skills within three points. To credit position removal we also required a strictly positive lower limit against Mean. The [decision record](result.json) gives all criteria and the first gain and loss identifiers. The same report counts ties, incomplete answers, letter frequencies and the 1387 cases where the correct wording does not occur verbatim in the passage.

## How much of the gain depends on the question?

The [additional audit](evidence-use.md) uses the same replies. It separates the 1,000 items with a question stem absent from the screened comparison sources from the 389 where that wording was reused. The latter include recurring instructions. The two groups can differ in difficulty. In the final column, the intact reader got both prints right and neither hidden condition got even one print right.

| Reader | Unmatched wording / 1,000 | Repeated wordings / 389 | Correct intact, missed with either field hidden / 1,389 |
| --- | ---: | ---: | ---: |
| Transfer | 260 | 114 | 39 |
| Labels | 380 | 199 | 80 |
| Mean | 390 | 193 | 71 |
| Cycle | 385 | 199 | 75 |

Among the 1,000 questions with unmatched wording, Cycle gained 125 answers over Transfer (12.50 points, 95% interval 9.00 to 16.10) and only five over Labels. Across all 1,389, hiding the question reduced Cycle’s advantage over Transfer by 3.96 points. Hiding the passage reduced it by 4.54 points. Most of the gain survived either change. In 75 cases Cycle answered correctly in both prints and failed on both prints under each erasure. These observations leave open how much of the decision comes from the alternatives themselves.

| Baseline | Gain lost with question hidden (points) | 95% interval | Gain lost with passage hidden (points) | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Transfer | 3.96 | 1.01 to 6.84 | 4.54 | 1.37 to 7.70 |
| Labels | −0.50 | −2.66 to 1.66 | −0.72 | −2.81 to 1.44 |
| Mean | 0.00 | −1.08 to 1.15 | 0.14 | −1.01 to 1.30 |

Entries subtract the masked Cycle advantage from the intact advantage. A negative value means Cycle did better relative to that reader with the field hidden. [All eight response patterns](access.json) are retained. These diagnostic contrasts cannot change qualification.

## Earlier skills and diagnostic questions

| Collection | Items | Transfer | Labels | Mean | Cycle | Cycle minus Transfer (95% interval in points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BiPaR novels | 182 | 59 | 58 | 56 | 56 | −6.04 to 2.75 |
| C³ quotations | 93 | 23 | 26 | 25 | 26 | −1.08 to 8.60 |
| C³ alternatives | 1819 | 1199 | 1181 | 1194 | 1187 | −2.20 to 0.78 |
| Logic development | 1569 | 416 | 685 | 698 | 703 | 15.42 to 21.15 |
| First training items | 256 | 65 | 245 | 230 | 234 | 60.16 to 71.88 |

The first two rows require both questions correct in both printings of the same passage. The earlier collections have been used in prior comparisons. The last two rows do not enter the test decision. The [source screen](roster.json) kept 1,389 of 1,594 official test items. It removed 11 duplicates, 125 normalized passage overlaps, 60 shared runs of 64 characters, five invalid questions and four layout or type failures. Pretraining exposure is unknown.

## From teacher to student

We printed each training question twice, moving the last option to the first position on the second sheet. Qwen3-VL-8B-Instruct supplied four next-letter scores on each image. Mean aligns the scores by alternative and averages them. Cycle subtracts scores at the same physical location, centers the differences and integrates them around the four positions. If each score is the sum of a content term, a location term and a page constant, this recovers every content contrast. Two views always fit, so an independent order is important for detecting model error.

| Teacher calculation | Correct / 11,671 | Loss (nats) | Mean rank | Exact top ties |
| --- | ---: | ---: | ---: | ---: |
| Original | 8299 | 1.8484 | 1.459 | 112 |
| Rotated | 8021 | 1.7132 | 1.504 | 153 |
| Mean | 8325 | 1.5643 | 1.451 | 72 |
| Cycle | 8301 | 1.5625 | 1.458 | 38 |

The first 256 eligible training items had a third, reversed view. After fitting positions to the first two observations, Cycle predicted the third view with root mean square error 2.22 logits and matched its top letter 211 times. Mean gave 1.73 and 219. These tests concern the teacher on training inputs. The teacher never read the test set in this experiment.

The frozen eye read 11,568 training questions in both printings and lost a line in 103 others. Each student saw those 23,136 pictures three times and replayed 80,136 earlier pictures once. Labels used the answer key for the new material. The other two students added a teacher distribution at temperature two. The previous tasks used the same losses in every run. All three shared the starting state, schedule, 14,918 updates and 78,364,418 trainable parameters. We used the final states.

## Two notices for local inspection

The [examples](bridge.json) were written for this check and fixed before running the students. They are separate from the benchmark. In the first, Yellow precedes Red, which precedes Blue. In the second, Red precedes Blue, which precedes Yellow. These are the first question and fixed print for both pages.

**First notice** · expected 黄队 · selected 黄队

![The entire printed notice with the selected option highlighted](bridge/4f7ef7838269aa7effcf8b0209ac3a066372329955b6b06e8f504c4968bd2d25.png)

Returned marks ![黄队](bridge/3decbb29acb916385b0f26a9a129671e32eab22438a0eb7cb47daf12791d3bcf.png) · [Glyph stream](bridge/a7613f5d4d5cc92e5ba76b5c42ad251784e15add55db97f79d40614f3aa54677.eqg) · [Positioned sheet](bridge/ab3fb1790beac82b48a7bfac256d7aae887d770813dc26dbee46c3a48f6e0ec1.eqs)

**Edited notice** · expected 红队 · selected 不能确定

![The entire printed notice with the selected option highlighted](bridge/48efdccef4c68a1ceeecc2faa386b5a3e5e7cd3c681a94b6286d0f702515d60b.png)

Returned marks ![不能确定](bridge/409a3a5fdc162463e9f15acc61f6610d250ba8506dfa8dd9d7e83248dd367173.png) · [Glyph stream](bridge/c46c3a095793c47b50b22de4b20971fca8d5a4b576d869bffc6da3018417a594.eqg) · [Positioned sheet](bridge/01b3d4672235de51e790bcadf7b2ba119abe8710089e0340ad1044d99de59cd0.eqs)

Cycle chose Yellow for both questions on the first notice and “cannot determine” for both on the second. Its choice changed with the notice and stayed the same when the question changed from first to last. It got two of eight responses right, the same count as Mean and Labels. Transfer got zero. The eight readings repeat four notice and question combinations in two typefaces.

For Cycle, each typed input, page image, positioned sheet and HTTP request reproduced the same answer pixels and glyph bytes on all eight layouts. [The desktop record](desk.json) includes all successes and failures. A tape that omits layout can behave differently when the marks are reflowed.

## What did the trial cost?

| Stage | Wall seconds | Measured board kJ | Allocated GPU GiB |
| --- | ---: | ---: | ---: |
| [Optical training inputs](course.json) | 173.0 | 18.5 | 0.09 |
| [Teacher pilot](pilot.json) | 200.8 | 45.1 | 16.78 |
| [Remaining teacher views](teacher.json) | 4329.3 | 1211.4 | 16.79 |
| [Labels](labels.json) | 1051.4 | 308.0 | 11.57 |
| [First Mean attempt](mean-unsealed.json) | 1093.0 | unavailable | 11.57 (log) |
| [Mean repeat](mean.json) | 1070.2 | 310.6 | 11.57 |
| [Cycle](cycle.json) | 1072.7 | 309.6 | 11.57 |
| [All answer files](write.json) | 853.9 | 131.8 | 1.38 |

One RTX 4090 D handled these stages serially. The two teacher stages include 23,598 image readings. Board energy is measured over each instrumented device interval and excludes host energy. Wall times also include setup inside the program. Earlier pretraining and Transfer training are separate. The first Mean fit finished and reloaded successfully, then failed to serialize a training count. Its original state is retained. Before any test output, we fixed the report and designated the full repeat as the only Mean comparator. The rerun changed 138 tensors, with largest absolute coefficient difference 0.00397. Neither reference nor answer quality determined which run was used.

The four readers shared the same optical weights and read each multiple-choice page from a common set of visual features. On the first four forms in each collection, all 112 independent calls reproduced the shared results. The [pixel audit](seal.json) checked 78,000 responses before scoring. The [recount](recount.json) reproduced every grade and 48 paired intervals. Checking the pixels, grading the answers and repeating the count took 238.6, 18.3 and 14.4 seconds respectively on one CPU core. Test wording, private responses and fitted student weights remain local. We keep this trial noncommercial under the [LogiQA 2.0 terms](https://creativecommons.org/licenses/by-nc-sa/4.0/).
