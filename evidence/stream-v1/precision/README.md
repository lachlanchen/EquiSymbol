# Storage and inference at step 8,192

All three decoders use the same 79,524,480-parameter model. The smaller files pack matrix rows into eight bits and, in the mixed case, feed-forward weights into four bits. The program reads the packed arrays directly. It stores float scales alongside the arrays.

| Single thread | Weight file, MB | Nats per target | Top one, /26,624 | Same winner | Prompt symbols/s | Cached symbols/s | Cache disagreements /429 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Float | 318.24 | 2.86482 | 12,215 | 100% | 654 | 45.5 | 0 |
| Eight bits | 80.80 | 2.86757 | 12,195 | 96.42% | 779 | 88.4 | 10 |
| Mixed | 57.31 | 2.88268 | 12,165 | 92.13% | 499 | 96.2 | 6 |

The [record](8192.json) reports 13 equally weighted development sources and three timed passes on a single logical CPU of a shared workstation. File sizes include scales and the learned frequency permutation. Agreement with the float winner on the 4,240 rare targets was 95.02% at eight bits and 89.55% for mixed precision. The last column compares each method with itself, using a complete prefix or a cached copy of that prefix. The integer dot products were exact on the scalar and vector fixtures, yet the two schedules occasionally choose different symbols. Keep these observations separate from the second checkpoint and any changes to the implementation.

[Measurement plan](../precision-plan.md) · [Reader](../../../radial/stream_precision.py) · [CPU matrix kernels](../../../radial/cpu/stream_dot.inc) · [Evaluation](../../../research/check_stream_precision.py)
