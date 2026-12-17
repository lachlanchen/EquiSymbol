# When overlapping views should count once

[Model](protocol.md) · [Lean proof](../../../research/formal/StreamArticle.lean) · [Kernel checks](theory.json) · [Implementation](../../../equisymbol/article_scale.py)

An answer may occur at one physical address that belongs to two fields of view. Sampling a window in proportion to its number of intervals, then taking an interval uniformly, gives twice as much probability to that address as to an address outside the overlap. Both fields can also have internally correct scores while their raw offsets favor different parts of the page.

## Probability on physical positions

Give each view $w$ of region $i$ a share $r_{wi}$ such that $\sum_w r_{wi}=1$. Use $1/m_i$ when $m_i$ views contain it and zero elsewhere. Define $a_w=\sum_i r_{wi}$. A neutral page has $g_w=a_w/\sum_j a_j$ and conditional probability $r_{wi}/a_w$. The pooled probability of every region is then $1/|I|$. The result holds for any partition of unity with positive row sums. A changed additive offset within a view cancels even after the correction. See “neutral”, “normalized” and “shift” in the proof.

This neutrality concerns constant local scores and zero learned weights. Learned scores can vary at two views of an identical address. The correction preserves the address and allows the views to disagree.

## Why train a distribution over views?

Write $h_w$ for the conditional probability of some correct region given a view and $g_w$ for its positive learned weight. Spread each annotated answer uniformly over the views containing it, then average over distinct answers to obtain a target $t$. For $P=\sum_w g_wh_w>0$, the theorem “answer_bound” gives

$$
-\log P\ \le\ \sum_{w:t_w>0}t_w\log(t_w/h_w)-\sum_wt_w\log g_w.
$$

This bound allows windows with $h_w=t_w=0$. The first sum is fixed when the local reader is frozen. The gap is the relative entropy of $t$ against the posterior over windows given the event of any correct answer. This leaves room for poor exact answers even with a well fitted gate. For example, a view can contain the right region while assigning nearly all its mass to another.

## A stopping check independent of the optimizer

For any number of views per question, the learned window logits are $\log a_w+x_w^\top v$. The empirical objective $J$ is average cross entropy plus $\|v\|^2/200$. Let $G$ be the mean of $\sum_w(g_w-t_w)x_w$ plus $v/100$. Theorems “affine_tangent”, “aggregate”, “residual” and “dataset” show for **every** alternative vector $u$ that

$$
J(v)-J(u) \le 50\|G\|^2.
$$

The proof sums the supporting planes of the categorical losses and completes the square in the quadratic penalty. No assumption about convergence of L-BFGS is needed. At 2,310 coordinates each bounded by $10^{-4}$ in absolute value, the worst permitted gap is 0.001155 nats per question in real arithmetic. The [solver](../../../research/article_scale/fit.py) records the stronger numerical estimate from the full residual. It uses double precision without interval arithmetic. These statements apply to the gate objective on fixed training features. They give no test accuracy guarantee.

Run `python -m research.check_stream_theory StreamArticle` with the shared Lean 4.12 mathlib project. The 13 statements were checked independently of the numerical data. `python -m pytest -q research/article_scale` checks normalization, the gradient, original addresses, alternative probability calculations and the decision boundary.
