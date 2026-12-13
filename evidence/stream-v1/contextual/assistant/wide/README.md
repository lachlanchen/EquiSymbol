# Recovering a character beyond the first proposals

An image occupies one position between 24 preceding characters and four following characters. With the same language weights, the reader recovered **612 of 636** modern readings, up from [593](../). It gained 19 and lost none (2.99 percentage points, 95% paired interval 1.73 to 4.43). It clears the [specified tolerance](plan.md) against the original standalone checkpoint, which had 605 successes. That comparison had 14 gains and seven losses, a difference of 1.10 points (−0.31 to 2.57). The evidence for an improvement over the original standalone reader is inconclusive.

This is a regression test. The previous errors were known before the proposal rule was fixed. Cases share modern readings, and the 10,000 bootstrap draws resample the 356 distinct readings with their associated rows. The drawing and its neighbours were supplied. The test measures a local character decision. It excludes automatic discovery of a line, the meaning of the whole page and arbitrary symbols without a modern equivalent.

| Evidence | Earlier assistant | Wider search |
| --- | ---: | ---: |
| Image | 477 | 477 |
| Left context alone | 281 | 281 |
| Image and left context | 579 | 586 |
| Both sides and image | 593 | 612 |
| Exchanged neighbours | 388 | 377 |
| Exchanged image | 115 | 113 |
| Target present in the proposal list | 604 | 632 |

By source, the wider search recovered 417/437 EVOBC readings, 157/161 Hanziyuan readings and 38/38 OBIMD readings. Only two targets needed more than one language piece. One was right. Development rose from 556 to 561 of 586.

## Why the short list works

For proposed reading *i*, let *v* be its optical logit, *l* the sum of log probabilities for all its language pieces, *f* the first of those terms, and *r* the sum for the right context following it. At the fixed weights,

```
S(i) = v(i) + 0.75 l(i) + 0.5 r(i) ≤ v(i) + 0.75 f(i) = U(i).
```

Both omitted log sums are nonpositive. The [reader](../../../../../radial/stream_bound_context.py) keeps the union of eight visual proposals and four language proposals, then fills to 64 by decreasing *U*. Among lists of this capacity containing the mandatory proposals, this minimizes the largest omitted upper bound. A winner strictly above that bound preserves the complete set of modes. The [Lean proof](../../../../../research/formal/StreamBound.lean) covers the bound, ties, capacity, and an explicit additive error budget. See the [five checked declarations](../../../theory/bound.json).

On the original inputs 573 winners cleared the bound. The smallest positive gap was 0.0401. If both sides moved by at most 0.0002, every such gap would remain positive. This is a sensitivity calculation. A uniform floating point error bound has not been proved. The first eight test readings differed from individual likelihood calculations by at most 0.000049 nats. On the stored scores, 567 of the 573 certified choices were correct. Of 63 without a certificate, 45 were correct. Neither a certificate nor a score normalized over 64 proposals is a probability of a correct historical interpretation.

[Development](dev.json) and [test](freeze.json) used one CPU core. The median test call on original input took 1.326 s. The complete test with exchanges and checks took 2,610 s. The [score](result.json) and [independent recount](recount.json) agree on all seven paired intervals. The [recount](../../../../../research/check_stream_bound_context.py) used exact fractions of the saved coefficients and scores. The 1,908 retained lists across three conditions had no tied maxima. Private passage and answer records stay local.
