# Can a page say when to change its spacing?

[Prospective design](protocol.md) · [Photographs and scoring](method.md) · [Nine Lean results](theory.md) · [41 fitted coefficients](../../../models/glyph-stream/page-rhythm/layout.json) · [Results](result.json) · [Recount](recount.json)

On two kinds of square print, choosing the spacing from the image increased the share of questions answered correctly in both option orders by **3.13 percentage points** (95% paired interval 0.78 to 5.66). The gain was larger on degraded pictures. Only 268 of 512 shaded pictures triggered the intended decision, well below our minimum of 90%. The automatic rule remains **optional**.

## Where the choice comes from

Forty quantities measure light and dark along scan lines and compare the two directions. An offset and forty weights forecast whether a page uses a horizontal square grid. The [fit](fit.json) saw 10,384 pictures made from 1,298 training questions printed in two layouts, with and without degradation, each in two orientations. It had no language answers. The 3,075-byte state also carries the feature means and scales. The page itself determines whether rows move. With a grey background or JPEG, an operation that inserts blank rows preserves every pixel, including the paper texture. An unchanged decision keeps the original. The [inversion check](../../../equisymbol/visual_dialogue/page_rhythm.py) covers the view before the language model's ordinary resizing.

The [new panel](selection.json) uses 32 eligible questions for each of eight subjects from [CMMLU](https://arxiv.org/abs/2306.09212), [release 1.0.1](https://huggingface.co/datasets/haonan-li/cmmlu/tree/efcc940752ea4a1ea94d2727f11f83858d64fc8e), CC BY-NC 4.0. We screened long overlaps and whole questions with our earlier adaptation and controls. Pretraining exposure is unknown. These are deliberately selected subjects. Scores cover this printed subset only. Both orders of the four alternatives must yield the correct letter and a natural end. The reader can give any reply. The typed control used the same content. Neither a score nor the question text entered the image decision.

| Layout (512 pictures each) | Classed as grid | Changed | Transposed positives | Pixel area change |
| --- | ---: | ---: | ---: | ---: |
| Square serif | 345 | 345 | 12 | 23.47% |
| Shaded JPEG | 268 | 253 | 9 | 9.11% |
| Proportional sans | 21 | 21 | 12 | 2.04% |

The detection targets were at least 90% of both grids, at most 5% of proportional pictures and at most 5% of all transposes. Positive decisions can leave the page in place if the image has no usable gaps. A transpose is an orientation control. Natural vertical writing has different geometry.

## Did reading improve?

| Layout | Spacing | Both of 256 | Single of 512 | Valid letters | Closed | Position count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shaded JPEG | automatic | 129 | 323 | 511 | 512 | 89008 |
| Shaded JPEG | forced | 133 | 324 | 511 | 512 | 94768 |
| Shaded JPEG | raw | 116 | 310 | 512 | 512 | 82624 |
| Proportional sans | automatic | 143 | 337 | 512 | 512 | 106125 |
| Proportional sans | forced | 136 | 335 | 512 | 512 | 150894 |
| Proportional sans | raw | 142 | 335 | 512 | 512 | 104208 |
| Square serif | automatic | 143 | 335 | 511 | 512 | 132346 |
| Square serif | forced | 138 | 331 | 511 | 512 | 142332 |
| Square serif | raw | 140 | 331 | 512 | 512 | 109192 |
| Text | — | 173 | 380 | 503 | 512 | 41988 |

The three figures in each cell give unchanged, automatic and forced readings.

| Both orders out of 32 | Square | JPEG | Proportional | Typed |
| --- | ---: | ---: | ---: | ---: |
| ancient chinese | 12 / 13 / 9 | 8 / 11 / 12 | 12 / 12 / 8 | 12 |
| arts | 20 / 20 / 19 | 14 / 16 / 17 | 22 / 22 / 19 | 25 |
| chinese food culture | 15 / 15 / 15 | 12 / 14 / 13 | 17 / 17 / 18 | 23 |
| chinese history | 28 / 27 / 28 | 21 / 24 / 26 | 25 / 25 / 24 | 26 |
| chinese literature | 15 / 14 / 16 | 14 / 16 / 15 | 16 / 16 / 17 | 22 |
| logical | 16 / 16 / 16 | 16 / 16 / 16 | 15 / 15 / 16 | 22 |
| modern chinese | 11 / 14 / 13 | 11 / 10 / 10 | 11 / 12 / 11 | 17 |
| world history | 23 / 24 / 22 | 20 / 22 / 24 | 24 / 24 / 23 | 26 |

Each difference uses 10,000 paired draws of the original questions within subjects, with equal weight per subject. Both prints and both option orders stay together. The comparison between automatic spacing and unchanged print on the mean of the two grid conditions is primary. A separate check requires the lower endpoint on proportional questions above −3 percentage points.

The gain on shaded grids was 5.08 points [1.17, 8.98]. On clean grids it was 1.17 [−1.95, 4.30]. Proportional answers gained 0.39 [−0.78, 1.56], meeting the protection margin. The difference from unconditional spacing on grids was 0.20 points [−1.76, 2.15]. The typed condition yielded 173 correct pairs, well ahead of the strongest pictured count of 143. A spacing correction can help without closing the visual reading gap.

## Transfer back to shorter answers

On the [previous 96 CMRC articles](../spacing-transfer/) this detector selected the changed view on every square case and left every proportional case in place. It recovered 75 of 192 square answers while keeping all 70 earlier proportional successes. Ten articles passed all four readings, compared with thirteen under unconditional spacing. The length and font distributions differ from the new task. This is a reconstruction from the previous outputs on byte-matched views.

## Execution

The [preparation](data.json) took 9.54 seconds inside the decision and inversion calls on 1,536 pictures, or 6.21 ms per picture on one CPU core. Reusing identical routes left 3,558 forward generations for 5,120 comparisons. All 3,558 stopped naturally. The [run](write.json) used the unchanged 8,767,123,696-parameter backbone and measured 192.99 seconds for this stage and 51.49 kJ across the GPU monitoring interval, including other board activity. Peak allocated memory was 17.40 GiB, with 22.02 GiB reserved. The 41 decision coefficients do not replace the language model.

The [standalone replay](replay.json) rebuilt the first question per subject on the three printed views in both orders and compared its deployed choice in the original batch. The [verified release](sealed.json) preceded the first score. The independent check reopened the original source records and packets and reproduced all twelve interval calculations. Source text, eligible rows, labels and answers remain private. The public model state was fitted on the earlier pictures only.
