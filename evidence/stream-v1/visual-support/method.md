# One reader, two decisions

[Protocol](protocol.md) · [Source check](course.json) · [Model](../../../equisymbol/visual_support.py) · [Numerical checks](../../../research/visual_support/test_support.py) · [Training](../../../research/visual_support/train.py)

**Which part of the image best answers this question?** The frozen reader ranks every permitted interval. A second question remains even when the best interval is clear. **Should the reader offer this quotation as evidence?**

## One vote per possible quotation

Let $x_i$ be the last contextual state at the phrase containing mark $i$. For a question and page, let $p_{s\ell}$ be the original reader's probability for the $\ell$ marks beginning at $s$. Use zero outside the permitted intervals. The expected feature of a quotation is

$$
m=\sum_{s,\ell}p_{s\ell}\ell^{-1}\sum_{i=s}^{s+\ell-1}x_i
=\sum_i x_i\sum_{s\le i<s+\ell}p_{s\ell}/\ell .
$$

Interchanging these two finite sums gives an implementation that does not build or read out a separate feature for each interval. Add $p_{s\ell}/\ell$ at $s$, subtract it at $s+\ell$ and take cumulative sums. The weight at $i$ equals the sum of all contributions that have begun and have yet to end. Each interval contributes its own probability in total, so the weights sum to one. A five-mark answer and a one-mark answer with equal probability each contribute half if those are the only choices. A plain sum of coverage would give the longer answer five times the influence.

For $T$ marks, width bound $W$ and feature width $D$, this costs order $TW+TD$ in arithmetic after the original interval scores, compared with $TWD$ for explicitly combining one feature vector per interval. The implementation uses the existing band and its reverse diagonals. Dense enumeration and automatic differentiation on four small bands, including a band much wider than its page, test the reduction and its derivatives.

## Reading the odds

Each candidate action has three possible outcomes. Let $C$ mean a correct region on a page that supports an answer, $M$ a missed region on such a page, and $A$ an unanswerable question. Reward a correct quotation by $u>0$, a correct refusal by $v>0$, and all other cases by zero. Offering the best region is optimal in expected reward when

$$
uP(C\mid x)\ge vP(A\mid x).
$$

Both actions score zero under $M$. For logits $c,m,a$ of a single categorical distribution this inequality is equivalent to $c-a\ge \log(v/u)$. This argument justifies a scalar score for the two actions. It does not imply the estimated probabilities are calibrated. Each released threshold comes from the same constrained calibration procedure as the controls.

The inputs are the leading contextual state, question mean, selected and expected region means, absolute question–selection difference and elementwise product. Each vector is normalized over 384 coordinates. Six further values measure log concentration, the gap to the second score capped at 32, entropy and the log lengths of question, page and selection. The scalar control zeroes all six contextual vectors. The two classifiers use 304,643 learned parameters apiece, plus 12 saved scale and center values. Only one would be needed in use. Including the original reader this is 20,823,787 values. Neither classifier can move either endpoint, choose a new answer or modify a returned image.

## What is separate from training?

The [two publisher collections](../visual-evidence/protocol.md) supply 83,148 training questions containing 55,046,795 pictured marks. We recovered 5,267 of 5,547 shapes in the frozen reader's visual lexicon by byte identity. The other 280 shapes account for 1,155 occurrences. Those positions still carry optical measurements.

Each count below is a number of requests. A repeated question and a repeated page may have appeared in different rows of the 335,002-question reading course. The two columns test literal strings separately.

| Training portion | Requests | Question already in reading course | Passage already in reading course |
|---|---:|---:|---:|
| English, answerable | 53,213 | 36,727 | 50,809 |
| English, unanswerable | 27,465 | 17 | 25,789 |
| Chinese, answerable | 1,061 | 1 | 0 |
| Chinese, unanswerable | 1,409 | 2 | 0 |

This imbalance could teach the classifier to recognize familiar English questions. The [calibration filter](../visual-evidence/learning.md) leaves 382 English and 276 Chinese requests. None has an exact match to an earlier question or passage in those columns. Both development collections have already been studied in this project. Exposure through unrelated pretraining remains unknown.
