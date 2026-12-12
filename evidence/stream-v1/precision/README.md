# Storage and inference at step 8,192

All three decoders use the same 79,524,480-parameter model. The smaller files pack matrix rows into eight bits and, in the mixed case, feed-forward weights into four bits. The program reads the packed arrays directly. It stores float scales alongside the arrays.

| Single thread | Weight file, MB | Nats per target | Top one, /26,624 | Same winner | Prompt symbols/s | Cached symbols/s | Cache disagreements /429 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Float | 318.24 | 2.86482 | 12,215 | 100% | 654 | 45.5 | 0 |
| Eight bits | 80.80 | 2.86757 | 12,195 | 96.42% | 779 | 88.4 | 10 |
| Mixed | 57.31 | 2.88268 | 12,165 | 92.13% | 499 | 96.2 | 6 |

The [record](8192.json) reports 13 equally weighted development sources and three timed passes on a single logical CPU of a shared workstation. File sizes include scales and the learned frequency permutation. Agreement with the float winner on the 4,240 rare targets was 95.02% at eight bits and 89.55% for mixed precision. The last column compares each method with itself, using a complete prefix or a cached copy of that prefix. The integer dot products were exact on the scalar and vector fixtures, yet the two schedules occasionally choose different symbols. Keep these observations separate from the second checkpoint and any changes to the implementation.

[Measurement plan](../precision-plan.md) · [Reader](../../../radial/stream_precision.py) · [CPU matrix kernels](../../../radial/cpu/stream_dot.inc) · [Evaluation](../../../research/check_stream_precision.py)

## Later checkpoint and choice

On the [same prefixes at 32,768 steps](32768.json) the eight-bit file passed both checkpoints. Its mean cost over float rose from 0.00275 to 0.00448 nats per symbol. Mixed precision lost 0.02947 nats at the later checkpoint, with only 90.60% agreement on the next symbol and 86.23% on the rare subset. This missed the [decision rule](decision.json).

| Single thread, step 32,768 | Nats per target | Top one, /26,624 | Same winner | Prompt symbols/s | Cached symbols/s | Cache disagreements /429 |
|---|---:|---:|---:|---:|---:|---:|
| Float | 2.65310 | 12,890 | 100% | 581 | 36.0 | 0 |
| Eight bits | 2.65758 | 12,850 | 96.16% | 690 | 76.2 | 13 |
| Mixed | 2.68257 | 12,828 | 90.60% | 455 | 84.0 | 16 |

## Making a prefix invariant to how it is evaluated

The [second experiment](../precision-causal-plan.md) holds arithmetic order fixed for the low-rank projection and for attention. An integer dot product already agrees exactly. Small floating-point differences that appear elsewhere in a layer can cross a quantization boundary in the next layer. At [step 8,192](causal/8192.json), fixing the projection alone left 8 disagreements in the eight-bit model and 15 in the mixed one. Fixing attention alone left 5 and 4. Changing both removed every difference, including at [step 32,768](causal/32768.json). Each check used 429 positions with 16,384 scores per position, comparing cached decoding against a full 512-symbol pass. The result concerns the measured machine and inputs.

For the eight-bit model with both changes, the two costs were 2.86715 and 2.65759 nats per target. Median cached throughput was 89.2 and 79.2 symbols/s, or 2.21 and 2.32 times the float baseline in those runs. Mixed precision remained below the agreement threshold. File sizes are unchanged.

Even with the cache fixed, only one of the four freely generated eight-bit sequences per checkpoint had the same IDs as the float version. Neither checkpoint was trained to answer these prompts. A one-step distribution check cannot decide which version of a tuned assistant to serve.

[Fixed-order kernels](../../../radial/stream_causal.py) · [Verification](../../../research/check_stream_causal.py)
