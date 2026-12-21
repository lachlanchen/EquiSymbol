# Value and weight in a page memory

[Study design](protocol.md) · [Lean source](../../../research/formal/RetainedSheet.lean) · [Kernel check](proof.json)

A common visual feature can carry much of a head's attention and still be dispensable. Consider a head giving probabilities $0.6, 0.2, 0.2$ to three locations with values $0,1,-1$. Its response is zero. Removing the first location leaves it unchanged. Removing either of the others changes it by $1/4$. In a document the calculation can differ across heads and depend on an unseen question. We therefore teach an image-only network two quantities per location.

### From a head to a page

Keep the query, the keys and values fixed. Removing a set $D$ of locations and renormalising the attention gives
$$
 (1-a(D))(y'-y)=\sum_{i\in D}a_i(y-v_i),
 \quad y=\sum_i a_i v_i.
$$
The left coefficient is positive whenever a positive mass survives. If every deleted vector equals $y$, removing them has no effect. The triangle inequality bounds the norm by $\sum_{i\in D}a_i\|y-v_i\|$. This ignores cancellation and can overestimate the change.

Measure distance in units of the weighted root-mean-square deviation $s$ within each head. If it vanishes, all positive-mass values already agree and we count zero. Cauchy–Schwarz gives $\sum_i a_i\|y-v_i\|/s\le1$. Pool the attention $m_i$ and the product $b_i=a_i\|y-v_i\|/s$ over observations with the same weights. An observation can be a head on one specific question. The predictor sees only the image. At a fixed page the resulting risk
$$R(D)=b(D)/(1-m(D))$$
bounds mean normalised movement weighted by **surviving** attention. Both the original weights and this reweighting matter. A head with little remaining mass receives little weight. This bound does not control a worst head or the subsequent nonlinear computation.

### Which sites to remove

For any fixed $\lambda$,
$$f_\lambda(D)=b(D)-\lambda(1-m(D))=\sum_{i\in D}(b_i+\lambda m_i)-\lambda.$$
At $\lambda=R(D)$, the gap $f_\lambda(D)$ is zero. A competing set with smaller linear score has a strictly smaller ratio. Thus selecting the smallest linear scores at this ratio proves global optimality among sets of that size. Starting with any feasible set, replacing it when the linear test improves the objective must terminate on a finite page. When a second set ties, either is optimal if both are minimal at this ratio. We retain earlier sites on the final tie. This is a finite instance of the [Jagannathan–Dinkelbach reduction](https://personal.utdallas.edu/~chandra/documents/lp/frctnl.pdf).

Let $B_i,M_i$ be nonnegative integer masses in the two measures, with respective totals $B,M$ including the extra bin. The exact ranking at a trial set $D$ is the ranking of
$$B_i(M-M_D) + M_i B_D.$$
No quotient, tolerance or approximate tie is needed to make that discrete decision. This certifies selection for the supplied rounded measures. Even a perfect solution can fit the actual page poorly.

### A check on predicted masses

Write $\hat f$ for the linear test computed from the predicted measures. Include the remainder bin when computing total variation. For every subset,
$$|\hat f_\lambda(D)-f_\lambda(D)|\le
\epsilon=\mathrm{TV}(\hat b,b)+\lambda\,\mathrm{TV}(\hat m,m),\quad\lambda\ge0.$$
Suppose $D$ has $|\hat f_\lambda(D)|\le\tau$, and no competing set $E$ improves the predicted linear objective by more than $\delta$. If $r>0$ lower bounds both true reserves $1-m(D)$ and $1-m(E)$, then
$$R(D)-R(E)\le(2\tau+\delta+2\epsilon)/r.$$
Indeed $f_\lambda(D)\le\tau+\epsilon$ and $f_\lambda(E)\ge-\tau-\delta-\epsilon$. Dividing each by its own reserve gives the inequality. Small reserves or poor estimates can make it uninformative.

The [17 formal statements](proof.json) include the vector identity, the zero-change case, the unit budget, weighted pooling, a necessary and sufficient linear comparison, threshold selection, strict descent, the subset error and the regret inequality. They use Lean 4.12 and the pinned mathlib. Numerical code, observational assumptions, pretraining exposure and generalisation remain outside that proof.
