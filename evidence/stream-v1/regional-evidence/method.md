# Teaching the cost of including a patch

[Study plan](protocol.md) · [Lean derivation](../../../research/formal/RegionalEvidence.lean) · [Audit](proof.json)

A photograph supplies patches of possibly unequal area. A user wants one region drawn in the original coordinates. A patch that is 45% foreground would be excluded by majority vote. If the best attainable overlap on this grid is 0.6, the same patch is worth keeping. The difference comes from the denominator of the score.

## The exact relation on each image

Write $a_i,b_i$ for the numbers of annotated and other pixels whose centres belong to site $i$. Let $A=\sum a_i>0$. For any proposed set $S$ write

$$
 I(S)=\sum_{i\in S}a_i,\qquad U(S)=A+\sum_{i\in S}b_i,\qquad J(S)=I(S)/U(S).
$$

For a trial price $r$ the best achievable excess $I-rU$ is
$$F(r)=\sum_i[a_i-rb_i]_+-rA.$$
Take each positive contribution. A zero contribution is indifferent. This construction is exact without any independence assumptions about patches or objects. Since $U$ is positive, the unique zero is $q=\max_S J(S)$. A maximiser includes every site with $a_i>q b_i$ and excludes those with $a_i<q b_i$. We include ties.

With $d_i=a_i-qb_i$, the regret is exactly
$$
 U(S)(q-J(S))=\sum_i\big([d_i]_+-1_{i\in S}d_i\big).
$$
The price changes with the picture. A small high-contrast object can have a low attainable overlap on a coarse grid. Its optimal foreground threshold is then $q/(1+q)$, below one half. A high-resolution boundary can make the two thresholds almost equal.

For labels we recover integer counts from the recorded binary64 fractions and the exact number of original pixel centres per patch, checking that division reconstructs every recorded value. Starting from zero, compute the best excess set, then use its achieved ratio as the next price until the excess vanishes. Each change strictly increases the ratio and can only delete sites. Integer cross-products decide all training comparisons. At scoring we also solve the annotation problem by a separate descending sort. The annotations determine $q$ for training and for diagnostics. The fitted Cost predictor needs none of these counts at inference.

## The training target and a bound

Set $w_i=a_i+qb_i$, $Z=\sum w_i$, and $p_i=a_i/w_i$. For a sigmoid output $t_i$ use
$$
 L(t)=-\frac1Z\sum_i(a_i\log t_i+qb_i\log(1-t_i)).
$$
A perfectly fitted prediction at or above one half chooses precisely the favourable sites, including ties. By contrast, using $q=1$ teaches the area fraction itself. The Cost probability is a **tilted target**. It cannot be interpreted as the literal chance that a random pixel is foreground.

For $S=\{i:t_i\geq 1/2\}$, the checked inequality is
$$
 \left[\frac{U(S)}{Z}(q-J(S))\right]^2 \le 4\big(L(t)-L(p)\big).
$$
A wrong decision at one site costs at most $2w_i|p_i-t_i|$ in the regret numerator. The squared probability error is bounded by the Bernoulli relative entropy in natural units. The Lean proof bounds it by the squared distance between square roots and then uses $\log u\le u-1$. Cauchy–Schwarz over sites completes the argument. The theorem concerns a **realised annotation**. It does not turn small average training loss into a generalisation guarantee. The factor $Z/U$ can be large for small regions. We measure the slack.

Area also has a decoding control. Substitute $a_i=(a_i+b_i)t_i$ and $b_i=(a_i+b_i)(1-t_i)$ in the ratio using only known cell sizes and model outputs, and choose a best set. This maximises a ratio of estimated masses. It need not maximise the expectation of a random ratio. Ratio thresholds have a long history, including [Koyejo and colleagues](https://proceedings.neurips.cc/paper_files/paper/2014/hash/98053046e0dce5c7d946c67b96a85e18-Abstract.html) on nondecomposable classification metrics and [Dai and Li](https://arxiv.org/abs/2206.13086) on segmentation. Here the experiment moves the **per-annotation** threshold into the supervision of an optical reader and measures its regret after projection to the original pixels.

## A shared visual model

Each view uses the stored final attention observations of the [earlier reader](../answer-region/method.md). Related work also extracts grounding signals from [language-model attention heads](https://arxiv.org/abs/2503.06287). For channel $j$ centre and scale each score as $(x_{ij}-\mu_j)/\max(\sigma_j,10^{-3})$. Use population moments of valid sites from all training records for Pooled or of this photograph for Relative. Clip the result to $[-8,8]$. Recentring within a photograph removes any common additive score per channel exactly in real arithmetic. The operation is motivated by [divisive normalization in vision](https://www.cns.nyu.edu/~david/courses/sm12/Readings/Carandini-NRN2012.pdf), without a claim that the circuitry is shared.

Use a 64-channel linear projection of these 1,152 inputs plus the positional vector $(1,x,y,x^2,y^2)$ from the original grid. Apply LayerNorm and GELU. Twice, concatenate the current state with its differences from the mean of valid sites in a centred three-by-three window and the mean on the page. Apply a 192-to-64 linear map, LayerNorm, GELU and a second 64-to-64 linear map. Add the result to the previous state. A final linear map gives the logit. Use separate parameters for each residual step. Exclude padding from all averages. This lets a local edge and a rare distant detail inform the same decision.

## Schedule

For each normalization and each objective, reset the random state to 1200435 and initialise the same network on the CPU with PyTorch defaults. Transfer to one GPU. Use 14 passes over the 6,468 cases with the same NumPy PCG64 permutation stream and batches of 32, padding the last batch by repeated training positions with zero weight. Optimise the per-photograph mean objective with AdamW, betas 0.9 and 0.999, epsilon $10^{-8}$, weight decay 0.01 and gradient norm cap 1. Warm up linearly over 120 updates to 0.0015 and decay by a cosine to 0.00005 at the final step. Use binary32 training, allowing TF32 matrix multiplication on the GPU. No stochastic augmentation, early stopping or selection. For an identical CPU path restore the final weights in binary32 with one core and infer one photograph at a time. Use binary64 for the ratio control after sigmoid conversion. Save logits, site selections and digests before evaluation. Compare the decoding controls to an independent ranking and the score to pixel intersections. Keep the primary decision even if a secondary comparison is favourable.
