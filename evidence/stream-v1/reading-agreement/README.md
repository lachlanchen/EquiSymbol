# When several passages repeat an answer

For 1,024 [new questions](../reading-navigation/), 41 replies changed when the reader summed evidence across identical visible marks. One change gained a whole match. Another lost one. The other 39 still missed. Both methods earned 46 exact matches against the first reference and 60 against any retained reference. The difference in first-reference matches was zero percentage points (paired 95% interval −0.29 to +0.29).

| Panel | Questions | Strongest address | Summed by visible answer | Changed |
|---|---:|---:|---:|---:|
| Earlier | 571 | 56 | 58 | 17 |
| Additional | 512 | 19 | 21 | 18 |
| New | 1,024 | 46 | 46 | 41 |

## Why the search can skip whole sets of answers

A three-mark quotation has only one possible end for each start. If it starts with a particular mark, the total mass of any such quotation cannot exceed the sum, over all matching starts, of their largest remaining contributions. Use the same bound after the second mark. Discard a family of continuations only when the bound is strictly below a known answer's mass. This handles repeated and overlapping sequences without assuming their occurrences are independent.

The [search](../../../equisymbol/reading_on/agreement.py) uses outward integer bounds, exact sums of the surviving binary64 weights and a saved original address for every answer. The rounding argument concerns the stored weights. It does not remove uncertainty in them. Of 691,836,012 candidate intervals across 6,321 model and question conditions, we needed 6,405 exact sums. The [independent check](recount.json) used length and initial mark instead of a prefix tree and verified all outputs and 72 intervals.

On the first 16 questions of each panel and three conditions, the search took 0.261 s and direct enumeration 18.478 s on one CPU core. Both received the same probabilities. This 70.7-fold ratio compares two implementations of the same sum. It excludes the reader, probability calculation and answer display. Exhaustive checks also ran on every changed primary reply.

## Which answers could be trusted?

Neither score produced a qualifying [threshold](calibration.json) on the earlier 1,083 questions. Even the 52 new returns with the strongest scores contained only 11 exact first replies by address or 13 by summed answer. Keep the original address method available for checking a quotation in its source. Neither score qualifies an answer for automatic acceptance.

[Plan](protocol.md) · [Formal check](kernel.json) · [Output and timings](seal.json) · [Results](result.json) · [Recount code](../../../research/reading_agreement/audit.py)
