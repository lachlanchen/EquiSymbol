# What the reader learned in training

[Training design](protocol.md) · [Shared starting point](pretrain.json) · [Resource decision](trial.json)

Each of four readers started with the same model weights, including a fresh predictor. Each received 1,417,344 question presentations in 44,490 updates, with repeats and alternative prints. These contain 814,449,060 pictured positions, of which 47,051,750 were covered during training. An additional 136,667,136 positions came from continuing the drawing task. The [first stage](pretrain.json) used 32,768 updates on 3,221,225,472 visual positions.

| Reader | Variation | Excess | Cosine | Away | Seconds | Peak GiB | Board kJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Blocked](blocked.json) | 0.283 | 0.714 | 0.003 | 0.308 | 897 | 5.271 | 147 |
| [Aligned](aligned.json) | 0.213 | 0.412 | 0.374 | 0.256 | 946 | 5.271 | 152 |
| [Offset](offset.json) | 0.288 | 0.515 | 0.196 | 0.230 | 941 | 5.271 | 152 |
| [Fixed](fixed.json) | 0.298 | 0.379 | 0.322 | 0.260 | 938 | 5.271 | 151 |

Each field of a training pair carries unit weight. Variation is the cosine loss that cannot be removed by changing the prediction while holding the sharing of measurements fixed. Excess is the additional loss due to the prediction. Together they yield one minus the mean cosine up to rounding. Away is the average fraction a position assigns to its neighboring sites, weighted by positions. Offset measures prediction of its own displaced targets.

These are measurements across training updates. The auxiliary prediction head is discarded for use. For each row the original files, training history, final cursor, initial signatures, exposure counts, board identity and costs were checked against the published hashes. Counts of questions, glyphs, masked sites, pairs and reconstruction probes matched block by block in all 350 records. All four fits used one RTX 4090 D. Peak measures device allocation. Energy comes from the difference in the board counter for the whole session and may include other work on that board. Each time excludes the earlier preparation, pretraining and evaluation stages.

## Can the readers still draw missing glyphs?

The [restoration comparison](drawing.json) returned images at 110,525 hidden and 18,403 visible positions from 13 collections. The spelling test reads the quantized output of the painter after lossless PNG compression and decompression. Its input contains no hidden vectors. A separate comparison searches for a nearby reference image. Neither score compares a free sentence with a reference sentence.

| Checkpoint | Hidden correct | % | Visible correct | % | Nearest image correct on hidden | Both retention checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| pretrain | 33,128 | 29.97 | 16,589 | 90.14 | 12,083 | Reference |
| blocked | 11,462 | 10.37 | 12,433 | 67.56 | 658 | Fail |
| aligned | 12,193 | 11.03 | 12,606 | 68.50 | 1,007 | Fail |
| offset | 12,036 | 10.89 | 12,492 | 67.88 | 722 | Fail |
| fixed | 12,255 | 11.09 | 12,565 | 68.28 | 699 | Fail |

Compared with pretraining, the aligned reader gained 2,035 hidden matches and lost 22,970. At visible positions it gained 6 and lost 3,989. The two signed changes are -18.94 and -21.64 percentage points. The registered limit is a loss of three points in either group. None of the four final readers retained both capabilities. The comparison took 21.152 seconds through the final measurement.

The first evaluation launch stopped in the course identity check, before a model was loaded. [The evaluator now enables gradients for the original CPU derivative test](https://github.com/lachlanchen/EquiSymbol/commit/714e3158), then returns to inference mode. Training, probes, outputs and grading rules were unchanged.
