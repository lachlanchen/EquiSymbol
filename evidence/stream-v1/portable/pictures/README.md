# Pictures in the eight-bit assistant

The smaller assistant meets the [specified tolerance](plan.md) on all five checks. On 8,836 of 9,070 requests both the action sequence and the returned surface matched the [floating point release](../../handwriting/affinity/). The packed model failed to end on one fewer request. Its word matrices use integer weights and per-row scaling. The optical networks and the learned path for choosing and returning pictures retain their original precision.

| Check | Requests | GPU float | CPU packed | Paired change, 95% interval in percentage points |
|---|---:|---:|---:|---:|
| Chinese handwriting | 2,270 | 1,918 | 1,909 | −0.79 to 0.00 |
| Different Japanese recordings | 980 | 456 | 450 | −1.12 to −0.20 |
| Historical pairs in order | 256 | 256 | 256 | 0.00 to 0.00 |
| Whole answer | 800 | 637 | 637 | −0.91 to 0.89 |
| Missing part | 800 | 326 | 325 | −1.39 to 1.13 |

The [full breakdown](result.json) includes the swaps, repeated drawings and changed order. The Japanese difference includes six losses and no gains. These are reused cases and the tests change hardware as well as precision. Historical pairs are questions about a supplied illustrated chart. [Finding a source and writing an explanation](../../illustrated/plan.md) is a separate test.

### One photo at a time

For the first 32 requests of each partition we also ran the same stored features singly. Median decoder times on one CPU core were 214 and 233 ms. Batch and single decisions matched on 63 of 64. In the remaining case the two leading conditional image probabilities were 43.81% and 43.26% singly. In the original batch of 64 the same images received 40.62% and 46.17%.

In a [diagnostic replay](grouping.json), replacing all other requests with identical copies reproduced every recorded change to the activations. All prompts in this comparison were 56 positions wide. At the output projection of block three the two runs first differed in one integer out of 35,840, with a maximum input difference of 2.69 × 10⁻⁷. At the last downward projection 2,064 integer codes differed. The ordinary and Walsh readouts agreed on each choice in both shapes. Across the full study their maximum slot difference was 3.06 × 10⁻⁵ with zero changes of winner. Preserve batch shape for replay. A single request is the interactive serving unit.

### Resources and reproduction

The packed language and camera bundle plus the two stroke encoders and the mixed adapter use **124,001,060 bytes** of weights, compared with 361,440,556 bytes with float language weights. Both represent 88,218,658 logical parameters. This excludes software, other optional readers and the reference collection. The full [emission](freeze.json) took 3,272 s on one CPU core, with a peak of 2.02 GB and no swap. That includes feature extraction and verification. The [live probe](probe.json) tests both ordinary text and picture actions.

[Runtime](../../../../radial/stream_compact_words.py) · [Emitter](../../../../research/emit_stream_packed_words.py) · [Scorer](../../../../research/grade_stream_packed_words.py) · [Grouping check](../../../../research/check_stream_packed_group.py)
