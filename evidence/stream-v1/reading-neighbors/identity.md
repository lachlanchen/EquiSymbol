# A ratio for each proposed reading

Suppose a mark on a photograph looks like either of two letters. A predictor trained to complete a sentence may give the first letter more probability simply because it is common. But the visual recognizer may already favor that letter for the same reason. The useful question for the neighbors is how much *more* common each letter becomes in this particular context.

For a direction \(d\), write \(p_d\) for its base rate, \(o_d\) for the likelihood of the central measurement and \(a_d\) for that of its neighbors. Let \(U,V\) be the two marginal probabilities of seeing those measurements. Under independence conditional on the direction, the joint weight is \(p_d o_d a_d\). Thus

\[
  \underbrace{\frac{p_d o_d}{U}}_{\text{optical posterior}}
  \underbrace{\frac{p_d a_d/V}{p_d}}_{\text{lift in context}}
  =\frac{p_d o_d a_d}{UV}.
\]

Normalizing over any fixed optical shortlist removes \(UV\). This calculation conditions on the direction being in the list. It assigns no remedy for a missing alternative. Multiplying the two posteriors directly would count the prior twice.

## Why draw competitors at their usual frequency?

For candidates \(d_1,\ldots,d_B\) let one slot have law \(q\), the conditional distribution given the neighbors. Draw the others independently with law \(p\), positive on the proposals. If slot \(i\) is the signal, the probability of the observed ordered list is
\[
q(d_i)\prod_{j\ne i}p(d_j)
=\frac{q(d_i)}{p(d_i)}\prod_j p(d_j).
\]
For a uniform signal location only the ratio affects the posterior on slots. A repeated direction can occupy several of them. Each has the same weight and must contribute to the denominator. This is the density-ratio reasoning behind [contrastive predictive coding](https://arxiv.org/abs/1807.03748). Our [implementation](../../../research/reading_neighbors/learning.py) uses a slot-independent scoring function, places the positive first, and includes an additional supervised loss on the optical alternatives. Finite data, cropped neighbors that share pixels, miscalibration and model capacity can all break the ideal calculation.

## When can context improve the decision?

Fix an optical observation. For each neighboring context \(c\), write \(m(c,d)\) for the true joint mass of seeing both that context and direction \(d\) at this observation. A common fixed choice \(a\) wins mass \(\sum_c m(c,a)\). Allowing a separate choice for each context wins \(\sum_c \max_d m(c,d)\). The gain is strictly positive if the fixed choice loses strictly in at least one context. An estimated score can instead reverse a correct choice. Suppose the model picks \(b\) over \(a\) and the scores are in joint-mass units. The true loss is bounded by the sum of the underestimation of \(a\) and the overestimation of \(b\). A margin exceeding that sum cannot reverse. These are conditional statements about an ideal decision or known error bounds. Accuracy has to be measured on real pages.

## What the proof and implementation check

The [Lean source](../../../research/formal/ReadingNeighbors.lean) formalizes the weighting and comparison arguments above. It also proves the support of the two towers for arbitrary site-local updates. After six doublings and one shift, every input to a prediction comes from one of the 64 preceding or 64 following rows. Measurements can share original pixels. The theorem concerns the observation rows. The [eleven declarations](kernel.json) were checked with Lean 4.12.0. The [predictor tests](../../../tests/test_neighbor_context.py) perturb the actual row and check every derivative at interior positions and boundaries. The [training tests](../../../tests/test_neighbor_course.py) compare all parameter gradients to direct enumeration including collisions and missing labels.
