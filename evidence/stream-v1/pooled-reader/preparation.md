# Training a reader at two visual resolutions

[What is being tested](protocol.md) · [Training procedure](learning.md) · [Independent count](recount.json)

## What the teacher supplied

The [alignment](alignment.json) places 53,646,087 training glyphs at the ends of 19,858,198 language pieces. A single pass through the first eighteen layers of the frozen language network supplied two 64-coordinate measurements per piece. The pass stopped before the last ten layers and never read out a word. A check on the first 34 tokens of a question found a minimum cosine of 0.99989 when the rest of the input was removed. This is a numerical check on one prefix.

The [teacher run](teacher.json) covered 87,966 training examples. The projection loop took 462.84 seconds. The full process to the last meter reading took about eight minutes on one RTX 4090 D. The two whole-board readings differed by 139.37 kJ (38.71 Wh), excluding CPU and storage. The signed-byte cache used 2,541,849,344 bytes. Its squared quantization error was 0.0104% of the squared projection norm. None of these costs belong to a single inference call. The cache and teacher are needed to reproduce training.

## How much training fits?

[Measured updates](trial.json) averaged 65.25 ms for visual pretraining and 19.96 ms for the reading objective including the scheduled drawing rehearsals. Each average covers 96 complete optimizer steps after warm-up. The reading trial also exercised the widest batches separately. The peak GPU allocation across both stages was 5.28 GiB. All those updates were discarded.

The timing rule selected 32,768 pretraining updates and three traversals for each of four reading conditions, equivalent to 44,490 reading updates per condition. The estimate was 35.6 minutes for visual pretraining and 59.2 minutes for the four continuations combined. Loading, checking, saving and evaluation take additional time. No reading result entered this choice.
