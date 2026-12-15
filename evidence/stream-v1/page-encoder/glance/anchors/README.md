# Can matching both sides of an omission improve reading?

The compact reader often matched the beginning of a correct answer but continued into another clause. In a [fixed Chinese example](examples/result.json) it selected 水。小红在纸 for 小明在纸上写了哪个字？ The requested mark 水 was the first cell. The correct starting cell alone does not specify where to stop. A new feature gave each possible gap support from ordered matches to the left and right. **It missed the improvement criterion in both languages.**

## What the reader sees

A chain pairs identical pictured marks in order. Each pair earns four points. Skipped cells on either stream incur a penalty. The [construction](design.md) finds the strongest chain on each side of an interval up to 96 marks wide. It tests three penalties (0, 2 and 8). Ordered requires the two exterior chains to appear in the same sequence in the question. Unrestricted allows them to reuse or exchange parts of the question. Both models have 15 new inputs mapped by 270 learned coefficients into the existing layout channels. A [bound on the matching score](limits.md) gives an exact saturation test for contiguous evidence with a positive penalty.

Each fit used the identical starting reader and the [More schedule](jobs.json) of 14,830 steps, totalling 472,448 presentations. Its 381,936 parameters include the new projection. Training took 259.3 seconds for [Ordered](ordered.json) and 269.7 for [Unrestricted](unrestricted.json) end to end on one RTX 4090 D, with 3.01 GiB peak allocated device memory. Relaxed removes order at inference from the trained Ordered reader. The [previous response archive](../innovation/) supplies More and the 40,566,178-parameter comparison on the same inputs.

## Exact interval hits

| Reused questions | Ordered | Unrestricted | Relaxed | More | Larger reader | Ordered, question erased |
|---|---:|---:|---:|---:|---:|---:|
| MLQA English, 374 |120|118|120|118|196|18|
| MLQA Chinese, 529 |37|36|37|36|49|8|
| XQuAD English, 1,190 |431|434|433|432|629|37|
| XQuAD Chinese, 1,190 |210|211|208|217|232|27|


The [paired article analysis](result.json) gives Ordered minus More of +0.53 percentage points in English (95% interval −1.34 to +2.41) and +0.19 in Chinese (−0.57 to +0.95) on MLQA. The lower limits against Unrestricted are also negative. Against the large reader, both lower limits fall below the registered −3-point threshold. The XQuAD uncertainty uses 48 articles per language rather than treating questions on the same article as separate replications.

On the Chinese MLQA set the new reader matched the correct start 80 times and the full answer only 37 times. On the four authored Chinese role reversals it changed the returned ink for both pairs without producing a single exact answer. It also missed all four English illustrations. These examples show what the query changed, without implying independent evidence.

## Cost of an ordinary answer

Median of five warm 64-question passes after a warm-up, in milliseconds per request. Each answer is computed separately. Times include measuring visual matches for the readers that use them.

| Hardware | Ordered | Unrestricted | Relaxed | More | Larger reader |
|---|---:|---:|---:|---:|---:|
| [One CPU core](cpu/result.json) |8.190|7.845|7.687|7.027|528.957|
| [RTX 4090 D](cuda/result.json) |5.251|5.727|5.879|4.469|18.571|

Ordered uses 0.94% of the parameters of the larger model. The measured time ratios are 64.58 on the CPU and 3.54 on the GPU, with lower accuracy. More remains faster and the portable model stays unchanged.


## Reproduction

The [score audit](audit.json) compared 933,330,366 scores for 19,698 decisions and found one maximum for each. The [independent recount](verification.json) rebuilt all 32,830 grades, including the 13,132 previously saved comparison records. It reproduced 20 article intervals, matched eight fresh reads to the original answers and checked 3,840 individual timing records. These are repeated development measurements. The reader selects a region from a supplied passage. It cannot establish the truth of the passage.

[Weights and minimal example](../../../../../models/glyph-stream/anchors/) · [registered evaluation](evaluation.md) · [recount code](../../../../../research/recount_stream_anchors.py)
