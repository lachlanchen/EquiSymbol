# Long answers remain scarce after lifting the length limit

A visual reader can quote an image sequence without assigning names to the marks. The [previous selector](../glance/parallel/) could choose at most 96. We kept its 381,666 parameters and original examples but [changed the objective](design.md). The new model assigns a start probability and a conditional probability to every possible final mark in the represented passage. It can return a long answer even across a window boundary. We preserve the original visual evidence at both endpoints and at every mark in between.

The [fit](fit.json) used 14,830 updates and 472,448 presentations, about 270 training seconds on one RTX 4090 D with 2,038,000,640 bytes of peak tensor allocation. The [training audit](widths.json) traced 673,632 accepted address presentations in the actual schedule. All had length at most 96. There were 240 exactly at that limit, including both Chinese prints where applicable. The new probability law therefore removed a constraint at inference while leaving a severe gap in supervision.

## What the search saved

An endpoint probability cannot exceed one. Once the highest remaining start probability is strictly below the best complete probability, no remaining span can win or tie. [Derivation and numerical scope](geometry.md) · [Implementation](../../../../radial/stream_horizon.py) · [Exhaustive audit](audit.json)

Across 3,283 intact questions, the search evaluated 13,300 of 1,547,080 possible starts, covering 3,682,435 of 593,545,796 legal endpoint pairs. That is 0.62% of the pairs, or 0.73% counting the extra padded positions processed in blocks. Restricting search to the four strongest starts changed six addresses. Greedy selection of just one start changed 425. The complete replay also included erased questions, checking 1,187,091,592 endpoint pairs and 26,264 responses in four conditions. The largest absolute log-score difference was below 1.34 × 10⁻¹⁵.

| Original ink and question | Conditional | First start | First four | More | Conditional with question erased | Difference from More in percentage points, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MLQA English, 374 | 118 | 116 | 118 | 118 | 15 | 0.00 [−2.94, 2.94] |
| MLQA Chinese, 529 | 35 | 34 | 35 | 36 | 6 | −0.19 [−2.08, 1.70] |
| XQuAD English, 1,190 | 428 | 416 | 428 | 432 | 33 | −0.34 [−2.67, 2.02] |
| XQuAD Chinese, 1,190 | 194 | 183 | 194 | 216 | 19 | −1.85 [−3.97, 0.36] |

[Full results](result.json) retain the 13 English XQuAD answers longer than 96 cells. These targets contained 98 to 149 marks. The new reader returned 3 to 41 marks on them and recovered none. It exceeded 96 once elsewhere, selecting 105 marks on a Chinese question. Chinese XQuAD also failed the prespecified −3 point retention limit. Keep the previous default. The most direct next test is to include authentic long answers in training while retaining a matched continuation on short answers.

The questions were reused across studies. Intervals came from 10,000 paired article resamples in each collection and language. The [long-page control check](controls.json) explains why More has 216 Chinese XQuAD hits here and 217 in the [run-matching comparison](../glance/landmarks/). This trial expanded the whole sequence before scoring, whereas the other aligned overlapping windows. On identical input images they agreed on every single-window address. For the 10 longer Chinese requests, three addresses changed and one additional exact answer resulted. For the 332 longer English requests, 64 changed, with 11 gains and 11 losses.

## Timing from prepared visual input

| Median pass divided by 32 questions | Exact bounded search | Exhaustive | More |
| --- | ---: | ---: | ---: |
| [One CPU core](cpu.json) | 7.43 ms | 11.51 ms | 7.55 ms |
| [One RTX 4090 D](cuda.json) | 5.92 ms | 13.38 ms | 6.12 ms |

The 32 requests were the first questions on 16 distinct paragraphs per language in XQuAD. Each method used one warm-up and five measured passes. Saved address and ink checks passed on every repetition. These are measurements of visual reading, search and transfer, with initialization and input conversion excluded. The large reduction in endpoint work had a smaller effect on complete latency because most remaining time was spent encoding the page.

[Recount the supervision](../../../../research/stream_horizon_widths.py) · [Compare the long-page controls](../../../../research/verify_stream_horizon_control.py) · [Output record](freeze.json) · [Registration](jobs.json)
