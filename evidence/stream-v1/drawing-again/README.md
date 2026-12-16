# Drawing after learning to answer questions

[Protocol](protocol.md) · [Original weights and study](../glyph-context/) · [Matched outcomes](result.json) · [Checked calculation](https://github.com/lachlanchen/ImagizedLanguageModel/blob/7f34dda0/references/ink_recall.md)

Channel scaling helped a visual reader recover **1,364 more hidden marks** after question training. The reader still fell 10,604 marks short of its earlier performance. All 256 replayed answers, including their original pixels and reported probabilities, stayed identical under both proposed changes. Neither change met the three-point retention rule. We retain the earlier model when restoration is the objective. The single compact question model retains its original, weaker drawing function.

## What the pictures convey

The same 771 development windows contain 110,525 hidden positions and 18,403 visible checks. The model produced each mark as a quantized image. We decoded the saved images in two ways. The fixed neural spelling head measured the information available to the trained system. A nearest-image comparison measured agreement under a separate distance to reference shapes. Neither is a human legibility rating. A negative distance result can reflect ambiguity, imperfect coverage, a different rendering or an incorrect drawing.

| Trained state | Spelling, hidden | Nearest, hidden | Spelling, visible | Nearest, visible |
| --- | ---: | ---: | ---: | ---: |
| Before questions | 57,822 | 45,142 | 18,308 | 16,812 |
| Shared reader | 45,854 | 32,141 | 18,090 | 16,166 |
| Canvas | 46,331 | 32,400 | 18,222 | 16,412 |
| Recall | 47,218 | 33,611 | 18,230 | 16,462 |

The difference between the two readouts was especially large for the **28,334 hidden ideographs**. The spelling head identified 4,816 before question training, 2,485 for Shared, 2,666 for Canvas and 2,776 for Recall. The respective nearest-image counts were 455, 205, 219 and 220. The extra gains improved the spelling head's count by 110 over Canvas but added only one net hit under the image comparison.

## Matched training

Both variants trained on 524,288 windows from the same 13 sources. The 402,653,184 positions included 75,361,318 hidden and 12,560,415 visible probes. Both received the same original masked inputs and clean targets. The pre-question checkpoint supplied training targets in representation space and for spelling. No external model supplied answers. The earlier checkpoint and optimizer are training costs. Neither is needed to run a proposed variant.

* [Canvas](canvas.json) refitted 262,912 existing drawing parameters. The complete reader has 16,377,335 learned parameters. It trained for 190.60 s, used 1.05 GiB peak allocated and consumed 53.11 kJ on the GPU board. An earlier launch stopped at a camera inventory check before the first training step. The recorded run used the constant from the original reader.
* [Recall](recall.json) refitted the same output layer and learned 9,472 scalars on keys, values and feed-forward channels shared over repeated visits. The complete reader has 16,386,807 learned parameters. It trained for 298.49 s, used 2.71 GiB peak allocated and consumed 86.19 kJ on the board. The extra vectors apply only to drawing. Both variants use a single copy of the recurrent weights.

Each fit took 4,096 updates on one RTX 4090 D. A prior [weight-space calculation](https://github.com/lachlanchen/ImagizedLanguageModel/blob/7f34dda0/references/ink_recall.md) found that scaling these rows and columns could undo only 1.92% of their squared displacement. This geometric limit gives no numerical bound on function recovery.

## How much returned

Against Shared, Recall gained 3,540 hidden spellings and lost 2,176, a net +1.23 percentage points [1.09, 1.38]. Against Canvas, it gained 2,990 and lost 2,103, +0.80 [0.67, 0.94]. Against pretraining it remained 9.59 points behind [9.24, 9.94]. Intervals resample whole windows within each source, preserving the alternative readings of the same mark. These repeated development scores do not establish performance on new books.

The [recount](../../../research/drawing_again/check.py) verifies 196 stored PNGs by digest and independently reconstructs all 20 paired contrasts from the archived decisions with 10,000 whole-window resamples. The individual book images, weights and predictions stay in the local research archive.
