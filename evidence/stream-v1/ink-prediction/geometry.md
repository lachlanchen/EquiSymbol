# Can a distance in glyph space certify a whole answer?

[Learning comparison](protocol.md) · [Lean source](../../../research/formal/InkPrediction.lean) · [Numerical test](../../../research/ink_prediction/rivals.py)

Consider a decoder that draws a mark, or a short sequence of marks, and uses their visual identity to look up its next input. The decoder has to commit. Two probability laws may give the same likely beginning to a word yet disagree about its last stroke. We seek a sufficient condition for commitment to the entire annotated action, including termination. This diagnostic uses supervised histories. It cannot provide a confidence score for an unknown fact.

## Geometry

Let $r$ be a target probability law on the available actions. During learning it combines the annotated next action $y$ (weight $3/5$) and the frozen typed reader (weight $2/5$). Let $q$ be the writer's law on the same alphabet. At resolution $k$ pool masses by the first $k$ physical events. Keep any earlier boundary. For each resulting group $g$, call the two masses $R_g,Q_g$. Write

$$
 A_k=\sum_g\sqrt{R_g Q_g},\qquad d_k=1-A_k,\qquad
 D=\tfrac14(d_1+d_2+d_4+d_\infty).
$$

This uses the [Bhattacharyya coefficient](https://encyclopediaofmath.org/wiki/Bhattacharyya_distance). Each square-root vector has unit norm. Half of its squared distance to its partner equals $d_k$. Cauchy–Schwarz within each group gives $A_1\ge A_2\ge A_4\ge A_\infty$. In particular

$$
 D=d_1+\tfrac34(A_1-A_2)+\tfrac12(A_2-A_4)+\tfrac14(A_4-A_\infty).
$$

Thus two paths that part early incur a larger loss for the same change in mass. With two point masses the exact charge is the fraction of levels that separate their paths. Two unfamiliar symbols need no semantic similarity labels for this distinction to be computed. Physical proximity alone does not establish shared meaning.

For logit $u_i$ and $q=\mathrm{softmax}(u)$, summing the softmax derivative within each group gives $\partial_i Q_g=q_i(1_{i\in g}-Q_g)$. Wherever all masses are positive,

$$
 \frac{\partial d_k}{\partial u_i}
 =\tfrac12 q_i\left(A_k-\sqrt{R_{g(i)}/Q_{g(i)}}\right).
$$

All children of one visible beginning receive the same relative correction at that level. The implementation pools only the first three resolutions and handles individual actions directly. Its symbolic gradient is compared with a separately differentiated loss. The derivative is an analytical calculation. The formal statements concern the probability geometry and decision rule.

## The nearest wrong decision

At a resolution where $y$ forms a singleton group, write $t=r_y>1/2$. On a wrong decision there is a rival $j\ne y$ with $q_j\ge q_y$, including any tie. Grouping preserves that inequality for the rival's group. In particular $q_y\le 1/2$. Collapse the rest to one group. By Cauchy–Schwarz the overlap is at most

$$
 B(t)=\sqrt{1/2+\sqrt{t(1-t)}}.
$$

The two-event tie attains this bound. A finer result retains the largest *competing* target mass $c_k=\max_{g\ne\{y\}}R_g$. For any rival group $g$, replace the two coordinates $\sqrt t,\sqrt{R_g}$ by their arithmetic mean. The inner product with $\sqrt Q$ cannot decrease if $Q_g\ge Q_y$. This loss of squared norm is exactly $(\sqrt t-\sqrt{R_g})^2/2$. Apply Cauchy–Schwarz again to obtain

$$
 A_k\le U_k=\sqrt{1-\tfrac12(\sqrt t-\sqrt{c_k})^2}\le B(t).
$$

The first bound is sharp at a single resolution. Pick a largest rival, make that replacement and divide the new vector by its norm. Its squared coordinates form a tied probability law, and the overlap equals $U_k$. This construction need not attain all resolution bounds simultaneously. Since $c_k\le1-t$, the rival test always gives at least the binary threshold. A diffuse set of alternatives can make the difference substantial. For instance, with target masses $(0.6,0.2,0.2)$ and matching writer masses $(0.49,0.255,0.255)$ the rival test can certify a unique choice without a majority.

Let $S$ consist of the resolutions that isolate $y$, including the complete path. A sufficient condition for the writer to select $y$ uniquely is

$$
 4D<\sum_{k\in S}(1-U_k).
$$

If the individual losses are available, it suffices that any one isolating level has $d_k<1-U_k$. If every supervised prefix including the last stop satisfies a sufficient condition, the deterministic free trajectory must follow the complete annotated path. This last implication assumes the same conditional laws for clamped and free processing. Numerical differences from padding, precision or caching can break that assumption. A failed sufficient test leaves the decision unresolved.

## Registered diagnostic

Before training, fix one eight-update block in each of 16 consecutive 128-update intervals, using PCG64 seed 1200513 to choose its index uniformly among 16. This covers 2,048 training requests and all their native decisions including stops. At the original and all three terminal models replay *the same* inputs using the actual physical hierarchy, regardless of the training objective. Use all 151,645 legal addresses and the frozen typed teacher on the authenticated cache. Count sites and complete annotated paths, giving the ordinary aggregate binary bound, the aggregate rival bound, any single rival bound, the complete level alone, a direct strict majority test and exact unique modes. Require an absolute slack of $10^{-10}$ in each total distance test and a quarter of this per single level in binary64 and check every implication against the direct comparison. This is a floating-point audit of exact inequalities. It does not formally certify machine arithmetic. Use one 4090 D, one host core, 20 GiB, no swap, at most 45 minutes; keep sample identifiers and cost. No held reference or model selection enters this check. A mismatch stops the diagnostic. Success affects neither the training loss nor the registered photographic test.
