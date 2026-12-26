# How much can the next visible choice change?

[Lean proof](../../../research/formal/TwinPrint.lean) · [Kernel receipt](proof.json) · [Objective](method.md) · [Original pooling inequality](../../../research/formal/InkPrediction.lean)

Let $p,q$ be the distributions over complete next actions on two layouts, given the same prefix. Combine all actions sharing the first physical edge, including both distinct stop edges. Call the resulting laws $P,Q$ and put $A=\sum_g\sqrt{P_g Q_g}$. The [training implementation](../../../research/twin_print/affinity.py) groups in log space. The [real first-step check](trial.json) independently sums the 151,645 action masses into 17,935 groups. One group has 53,021 actions. Equating a group to its most likely action would lose much of its mass.

## A sharp threshold

Suppose $P_a\ge P_b$. If $Q_b\ge Q_a$, then

$$
 A^2\ \le\ 1-\tfrac12(\sqrt{P_a}-\sqrt{P_b})^2.
$$

The upper bound is **attainable** for every first distribution. Write $x=\sqrt P$, $y=\sqrt Q$. These are nonnegative unit vectors. Replace entries $a,b$ in $x$ by their mean to form $z$. In a conflict this can only increase the inner product with $y$. Projection costs $(x_a-x_b)^2/2$ in squared norm. Cauchy–Schwarz now gives the inequality. Taking $y=z/\|z\|$ achieves equality, with the rival exactly tied. This is why the sign must be strict in a preservation test.

Consequently it suffices to check the bound with the runner-up $b$ to preserve the winner against every other edge. This is a statement about edge **modes at a given history**, including competition with stop. A reader selecting entire actions can choose a different first edge from the mode of the marginal. Later prefixes can differ.

## Which part of the objective changes?

For action $i$ belonging to edge $g$, write $w_g=\sqrt{P_g Q_g}/A$. On the positive support,

$$
 -\tfrac12\log(p_i q_i)-\log A
 = -\log w_g -\tfrac12\log\left(\frac{p_i}{P_g}\frac{q_i}{Q_g}\right)-2\log A.
$$

Even the mean of the two negative log likelihoods includes one copy of the edge disagreement cost. The intervention doubles its coefficient. It leaves the two within-edge conditional terms in place. Moving probability among actions within one edge without changing its total cannot change the extra penalty. The original pooling inequality establishes that grouping can increase overlap. Agreement at the edge can hide different later strokes. The bound $-\log A\ge1-A$ follows from concavity of log.

None of these statements guarantees correctness. Give both layouts the same two-edge law $(u,1-u)$ with $0<u<1/2$ and designate the first edge correct. Agreement is then perfect even for arbitrarily small $u$. A genuine answer test must measure both layouts and both questions. The Lean results concern exact real arithmetic. The tests separately check floating-point sums, gradients and the rounded export.
