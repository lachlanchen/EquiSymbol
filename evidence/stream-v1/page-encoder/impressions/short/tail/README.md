# The smaller output layer preserves accuracy on new gaps

The output layer with 1,150,844 parameters met the [separate replication criteria](design.md). We offer it as an alternative to the layer with 12,820,700 parameters. Across 10,704 natural gaps it lost nine correct images. The paired 95% confidence interval for the difference was −0.327 to +0.159 percentage points. This excludes a one-point loss. A 0.327-point loss still fits the observations.

The original [allocation study](../README.md) remains inconclusive on its own. It had too few hidden targets outside the group of 2,048 frequently printed shapes. This follow-up used the **same five terminal classifiers** and the same visual model without further training. We screened 669 different MLQA article groups, 413 in Chinese and 256 in English. All passed the original training overlap screen. Groups reserved for free answers were excluded. No questions or answer locations were used. Articles can share a topic or phrase even after screening.

## Gaps chosen without using frequencies

All columns after the denominator count exact matches of 256 image bytes. The holes occur in eight groups chosen independently of ink frequency.

| Natural gaps | Hidden | Dense | Shared, original | Shared, compiled | Random | Frequency |
|---|---:|---:|---:|---:|---:|---:|
| All | 10,704 | 5,655 | 5,555 | 5,551 | 5,569 | 5,646 |
| Ideographs | 5,585 | 1,748 | 1,652 | 1,648 | 1,661 | 1,747 |
| Outside the frequent set | 252 | 7 | 7 | 7 | 7 | 12 |

On ideographs the frequency allocation gained 86 correct images over an equally sized random allocation (95% interval +0.990 to +2.102 percentage points). Against dense it lost one (−0.428 to +0.393 points). Overall the frequency model gained 87 and lost 96 against dense. It recovered 3,342/4,096 English positions compared with 3,347 for dense, and 2,304/6,608 Chinese positions compared with 2,308. The unchanged name reader read 5,367 raw predictions correctly and 5,646 after frequency allocation. This second step gained 392 names and lost 113.

## Preferentially hiding less frequent shapes

In a separate pass on the same articles, the mask preferentially covered letters and numbers outside the most frequent group. The selection changes both spacing and predictability. These 10,704 gaps do not represent a second sample of articles.

| Targeted gaps | Hidden | Dense | Shared, original | Shared, compiled | Random | Frequency |
|---|---:|---:|---:|---:|---:|---:|
| All | 10,704 | 5,271 | 5,232 | 5,229 | 5,234 | 5,298 |
| Ideographs | 5,814 | 1,283 | 1,246 | 1,244 | 1,250 | 1,313 |
| Outside the frequent set | 3,492 | 12 | 5 | 5 | 6 | 39 |

The outside positions spanned 431 articles. The frequency model gained 30 and lost three on these positions (+0.773 points, interval +0.371 to +1.195). It recovered 35/3,363 in Chinese and 4/129 in English. Even this improved rate is **only 1.12%**. All targets had pictures in the bank. The ability to display an unknown original is independent of the ability to infer a missing one. Preserve the original ink when it is available.

## Checks and scope

Each interval used 10,000 paired resamples of article groups within language. We saved raw drawings and all alternatives before comparing them with the originals. Reconstructing the five score fields at 42,816 sites including visible controls yielded no ties or address discrepancies. The alternative compiled frequency computation changed no winning indices. A smaller readout can still be slower. This study reduces the total for this task from 52.51 million to 40.84 million learned parameters with the same 12,377,088-byte bank.

[Address commitments](sources.json) · [Prediction record](freeze.json) · [Natural counts](natural.jsonl.gz) · [Targeted counts](targeted.jsonl.gz) · [All comparisons](result.json) · [Code](../../../../../../research/grade_stream_tail.py)
