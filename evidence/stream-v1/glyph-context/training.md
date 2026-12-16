# What the reader learned in training

[Training design](protocol.md) · [Shared starting point](pretrain.json) · [Resource decision](trial.json)

Each of four readers started with the same model weights, including a fresh predictor. Each received 472,448 question presentations in 14,830 updates, with repeats and alternative prints. These contain 271,483,020 pictured positions, of which 15,656,710 were covered during training. An additional 45,539,328 positions came from continuing the drawing task. The [first stage](pretrain.json) used 32,768 updates on 3,221,225,472 visual positions.

| Reader | Target energy | Prediction energy | Product | Distance | Seconds | Peak GiB | Board kJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Direct](direct.json) | 0.893 | 0.002 | 0.000 | 0.895 | 401 | 7.642 | 109 |
| [Shared](shared.json) | 0.893 | 0.405 | 0.406 | 0.485 | 400 | 7.642 | 110 |
| [Shifted](shifted.json) | 0.893 | 0.032 | 0.032 | 0.860 | 393 | 7.642 | 109 |
| [Text](text.json) | 0.908 | 0.286 | 0.287 | 0.619 | 392 | 7.642 | 109 |

Each entry is an average over repeated positions with the target centered within its picture class. The inner product and the two squared vector lengths determine the squared distance. The conditions differ in their targets or gradient, so their absolute losses do not rank individual readers on the same task.

These are measurements across training updates. The auxiliary prediction head is discarded for use. For each row the original files, training history, final cursor, initial signatures, exposure counts, board identity and costs were checked against the published hashes. Counts of questions, glyphs, masked sites, pairs and reconstruction probes matched block by block in all 116 records. All four fits used one RTX 4090 D. Peak measures device allocation. Energy comes from the difference in the board counter for the whole session and may include other work on that board. Each time excludes the earlier preparation, pretraining and evaluation stages.

## Can the readers still draw missing glyphs?

The [restoration comparison](drawing.json) returned images at 110,525 hidden and 18,403 visible positions from 13 collections. The spelling test reads the quantized output of the painter after lossless PNG compression and decompression. Its input contains no hidden vectors. A separate comparison searches for a nearby reference image. Neither score compares a free sentence with a reference sentence.

| Checkpoint | Hidden correct | % | Visible correct | % | Nearest image correct on hidden | Both retention checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| pretrain | 57,822 | 52.32 | 18,308 | 99.48 | 45,142 | Reference |
| direct | 45,631 | 41.29 | 18,117 | 98.45 | 32,321 | Fail |
| shared | 45,854 | 41.49 | 18,090 | 98.30 | 32,141 | Fail |
| shifted | 45,539 | 41.20 | 18,115 | 98.44 | 32,155 | Fail |
| text | 45,686 | 41.34 | 18,085 | 98.27 | 32,064 | Fail |

Compared with pretraining, the shared reader gained 2,401 hidden matches and lost 14,369. At visible positions it gained 5 and lost 223. The two signed changes are -10.83 and -1.18 percentage points. The registered limit is a loss of three points in either group. None of the four final readers retained both capabilities. The comparison took 22.897 seconds through the final measurement.

## Where the loss occurred

The Shared reader lost hidden-glyph accuracy in all 13 collections. The cause cannot be isolated to one type of writing, one book or the extra teacher. The other three ways of adapting the same reader have almost the same weakness.

| Collection | Hidden | Correct before | Correct after |
| --- | ---: | ---: | ---: |
| early-books | 392 | 74 | 56 |
| minimind | 9166 | 2579 | 1607 |
| wikipedia-en | 9182 | 6039 | 5027 |
| wikipedia-zh | 9188 | 2654 | 1788 |
| cosmopedia | 9213 | 6274 | 5077 |
| csg | 9210 | 1840 | 1040 |
| fineweb | 9216 | 5040 | 4080 |
| stories | 9197 | 7806 | 6846 |
| library | 8934 | 5906 | 4748 |
| finemath | 9195 | 6170 | 5142 |
| more-wiki | 9207 | 5810 | 4823 |
| more-csg | 9210 | 1765 | 957 |
| textbooks | 9215 | 5865 | 4663 |

The [training schedule](library.md) and [teacher measurements](sensitivity.md) describe the other evidence. We keep the pretrained painter for restoration. Later tests of the fixed reader measure its performance on questions. They cannot overturn a failure on this separate task.
