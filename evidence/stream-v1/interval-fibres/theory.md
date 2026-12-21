# Preserving the reader’s choice of words

[Experiment](protocol.md) · [Lean 4 proof](../../../research/formal/IntervalFibres.lean) · [Kernel audit](proof.json)

A printed word may admit many ways to quote it. A single sign may permit only one. The question is whether the *number of possible ways to be precise* should change which word the language model thinks is relevant.

## Two levels of evidence

Call each admissible pair of boundary runs $i$ and its set of legal exact cuts $J_i$. Each cut contains the original visible marks. These sets are disjoint, can have different sizes and omit pairs with no legal cut. Let $p_i>0$ sum to one. Given local scores $b_{ij}$ let $q_{ij}=\exp b_{ij}$, $Z_i=\sum_{j\in J_i}q_{ij}$ and $T=\sum_i p_iZ_i$. Compare

$$
F_{ij}=p_i q_{ij}/T,\qquad C_{ij}=p_i q_{ij}/Z_i .
$$

Flat assigns mass $p_i Z_i/T$ to the pair. It preserves all coarse masses if and only if the local partition sums are all the same. If the local scores are zero, $Z_i=|J_i|$. The analogous multiplicity in a statistical ensemble is a count of accessible microstates. For example, a binding site with three equally weighted conformations contributes three times the weight of a site with one. That is appropriate when the states themselves are the units of interest. If $p$ already represents a distribution over sites, counting those conformations again changes the distribution. Here $b$ is dimensionless. There is no claim of a physical temperature or biological mechanism for the reader.

Conserve gives the stipulated mass $p_i$ to every pair, and preserves all within-pair odds. In fact those two conditions force every single cut probability. Sum $r_{ij}q_{ik}=r_{ik}q_{ij}$ over $k$ and divide by the positive $Z_i$. An arbitrary additive score common to a pair cancels completely. Independent changes to the odds of two cutters within the same pair can still affect the chosen interval.

## What is lost in imposing the constraint?

Use relative entropy in natural units, with zero terms in the first argument contributing zero. For every nonnegative $R$ with the same pair masses $p$,
$$
D(R\|F)=D(R\|C)+D(C\|F).
$$
Indeed $\log C_{ij}-\log F_{ij}=\log T-\log Z_i$ is independent of $j$. Summing against $R$ or $C$ gives the same extra cost $\log T-\sum_i p_i\log Z_i$. Since $D(R\|C)>0$ whenever $R\ne C$, the correction is the **unique** closest law to Flat in this direction of relative entropy. This is a finite example of [information projection](https://web.mit.edu/course/6/6.291/www/handouts/csiszar_Idiv.pdf). The application here concerns the transition from learned visual runs to exact original glyphs.

For an annotated cut $(i,j)$ the corrected loss is $-\log p_i-b_{ij}+\log Z_i$. A local score at any other pair has zero direct derivative. Flat instead gives a derivative $F_{kl}$ at every off-target pair. In a shared network parameters contributing to these scores can still be updated by the rest of the loss.

## A limit on the interpretation

Suppose one pair has mass 0.6 with three equal cuts and another has 0.4 with one cut. Conserve gives each cut in the first pair 0.2. Its most probable **individual** output comes from the second pair. The theorem protects sums and local ratios. It makes no accuracy guarantee for a single quotation.

The 19 declarations use finite sums, positive local evidence and real arithmetic. The checked minimum includes competing distributions containing zero masses. The numerical implementation needs separate tests for the finite mask, padded rows and floating point reductions.
