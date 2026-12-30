# The weight of one phrase in a visual answer

Take the question groups from a single visual field, with positive widths normalized to sum to one. Let $w_i$ be group $i$’s share of visible marks and $r_i$ its learned log score. Padding is outside the sum. The marks can be strokes or glyphs assigned by the camera. The probability calculation makes no independence assumption about them.

The [reader](../../../equisymbol/phrase_risk.py) computes the local logit $L=\log \sum_i w_i e^{r_i}$ using a maximum shift. Its sensitivity to an additive change in $r_i$ is $u_i=w_i e^{r_i-L}$. This explains why one short phrase can matter. A single group with $r_i>t-\log w_i$ suffices for $L>t$ even if every other group scores far below $t$.

The [Lean file](../../../research/formal/PhraseRisk.lean) gives twelve results over the reals. It proves that $u$ is a probability vector, that the directional derivative in direction $d$ is $\sum_i u_i d_i$, and that

$$\sum_i w_i r_i\leq L\leq\max_i r_i,\qquad L-\sum_i w_i r_i=\sum_i w_i\log(w_i/u_i).$$

The gap is a relative entropy in the direction from widths to the sensitivity weights. Subdividing a phrase while preserving its score and total width leaves $L$ unchanged. Recomputing the contextual vectors after resegmentation can change both scores and decisions. The bounds compare the two pooling rules **at fixed scores**. In the [experiment](protocol.md) the networks learn separately.

A useful special case has a null distribution $p(x)>0$ over whole observations and one alternative distribution per putative missing group. At a fixed geometry suppose each $p(x)e^{r_i(x)}$ sums to one over $x$. Randomly choosing a missing group with law $w$ gives a normalized alternative whose log likelihood ratio against $p$ is exactly $L$. Its conditional probability of component $i$ is $u_i$. The last three statistical results concern this construction. Question-level supervision alone supplies no evidence that the fitted network satisfies its assumptions.

The decision threshold follows separately. With one unit for a correct acceptance, a cost of three for a false acceptance and zero for review, the expected net value of accepting is positive exactly when the **true** success probability exceeds three quarters. The estimated probabilities must be tested on real answers and locations.

The [kernel record](kernel.json) lists every checked declaration. The [tests](../../../tests/test_phrase_risk.py) compare padding and a literal expansion to physical sites, autograd, the observed and ordinary reader, the two training passes through the same initialization, calibration and two clustered resampling implementations. This proof covers the finite reductions. It gives no guarantee of answer correctness or deployment safety.
