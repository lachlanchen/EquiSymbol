# Training a reader at two visual resolutions

[What is being tested](protocol.md) · [Training procedure](learning.md) · [Independent count](recount.json)

## What the teacher supplied

The [alignment](alignment.json) places 53,646,087 training glyphs at the ends of 19,858,198 language pieces. A single pass through the first eighteen layers of the frozen language network supplied two 64-coordinate measurements per piece. The pass stopped before the last ten layers and never read out a word. A check on the first 34 tokens of a question found a minimum cosine of 0.99989 when the rest of the input was removed. This is a numerical check on one prefix.

The [teacher run](teacher.json) covered 87,966 training examples. The projection loop took 462.84 seconds. The full process to the last meter reading took about eight minutes on one RTX 4090 D. The two whole-board readings differed by 139.37 kJ (38.71 Wh), excluding CPU and storage. The signed-byte cache used 2,541,849,344 bytes. Its squared quantization error was 0.0104% of the squared projection norm. None of these costs belong to a single inference call. The cache and teacher are needed to reproduce training.

## How much training fits?

[Measured updates](trial.json) averaged 65.25 ms for visual pretraining and 19.96 ms for the reading objective including the scheduled drawing rehearsals. Each average covers 96 complete optimizer steps after warm-up. The reading trial also exercised the widest batches separately. The peak GPU allocation across both stages was 5.28 GiB. All those updates were discarded.

The timing rule selected 32,768 pretraining updates and three traversals for each of four reading conditions, equivalent to 44,490 reading updates per condition. The estimate was 35.6 minutes for visual pretraining and 59.2 minutes for the four continuations combined. Loading, checking, saving and evaluation take additional time. No reading result entered this choice.

## Training the common starting point

The 382,551-parameter [pretraining run](pretrain.json) completed all 32,768 updates in 2,143.7 seconds on one RTX 4090 D. Sampling 128 windows of length 768 per update gave 3,221,225,472 positions, including repeats. The process reached 1.93 GiB of allocated GPU memory and 7.62 GiB in the host control group with no swap. The same board's cumulative energy counters differed by 632,954 J (0.176 kWh) during the run. That interval includes any other work on the board and excludes host energy.

During the last 128 training updates the reader recovered 721,583 of 2,354,736 masked marks and 355,138 of 392,470 visible marks at sampled sites. Both measurements are on training examples. The subsequent question comparison begins from this one checkpoint (SHA-256 `5d09e39f481cc88dbfc332e91a77bf986421a59248a71b398ba5d3acb713889f`). It cannot be decided from the drawing loss.
