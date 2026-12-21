# Which visible beginnings should a reader predict?

[Lean source](../../../research/formal/CalibratedInk.lean) · [Kernel report](proof.json) · [Numerical example](example.json) · [What ten votes can rule out](ten.md) · [Population experiment](protocol.md) · [Training command](../visual-lessons/)

A visual writer has to decide when to stop. Consider three possible next actions in the actual writing alphabet, the close symbol and the two words **book** and **books**. The words share their first four glyphs. Suppose that the next step closes 334 times in 1,000, and each word follows 333 times. This is a constructed law. The close action wins by one vote.

| Next action | True probability | Minimizer with square-root affinity | Minimizer with the power score |
|---|---:|---:|---:|
| close | 0.334 | 0.330326 | 0.334 |
| book | 0.333 | 0.334837 | 0.333 |
| books | 0.333 | 0.334837 | 0.333 |

Both objectives include the full negative log likelihood. Both receive the same perfectly informed teacher. The score changes the decision from stopping to writing. The effect on expected log loss is small, about $0.000044$ bits at that step. A wrong stopping decision can nevertheless change the rest of the reply.

## The order of averaging matters

Fix a visual history. Let $P$ be the next-action distribution, $Y$ the observed action and $T$ a second view. In both objectives the target is $R=0.6e_Y+0.4T$. Work on the groups defined by the first one, two or four physical events of each action and on complete actions. Carry the end marker through any unused positions. At a group of probability $p$, write $r$ for its random target mass and $q$ for its forecast.

With $T=P$, the expected coefficient of $\sqrt q$ in the affinity is

$$
c(p)=p\sqrt{0.6+0.4p}+(1-p)\sqrt{0.4p}.
$$

The square root acts **before** averaging. Its mean falls below $\sqrt p$ in the interior, by a factor that depends on the group's probability. Thus the gradient generally varies by group even at the true law. For the example, let $a,b,d$ denote the forecast for the close and the two words. Apart from constants, the expected loss is

$$
-\sum_i P_i\log q_i
-c(.334)\sqrt a-\tfrac34 c(.666)\sqrt{b+d}
-\tfrac14 c(.333)(\sqrt b+\sqrt d).
$$

If $a$ is largest, then $a\ge1/3$ and the smaller of $b,d$ is at most $1/3$. Moving $1/10{,}000$ of probability from $a$ to that smaller coordinate strictly improves the score. The theorem **mode_reversal** proves this comparison by rational bounds on square roots and logarithm increments. Any minimum is interior because all three actions have positive probability and the likelihood diverges at the boundary. Strict convexity gives uniqueness. The last two observations are ordinary analytical arguments outside the Lean certificate.

[The numerical calculation](../../../research/fair_ink/oracle.py) uses the equality of marginal gains at an interior optimum. If $Q_g$ is the mass of group $g$, the gains are

$$
b_i=P_i/q_i+\tfrac18\sum_{\ell} c(P_{g_\ell(i)})/\sqrt{Q_{g_\ell(i)}}.
$$

Reweight by $q_i b_i$ and normalise. Every run must end with a small range of $b_i$. Convexity bounds the remaining objective gap by this range, since the dot product with the difference of two probability vectors is at most the range. This is a numerical stopping test, with no general convergence claim for the iteration. A separate sum over the possible observations verifies the values and the gradients. The table reports the solution on its three positive actions.

[The full-alphabet check](../../../research/fair_ink/example.py) retrieves these three paths from the deployed alphabet. The joint training kernel uses finite logits. We assign −100 to the other 151,642 addresses for this gradient check, giving under $10^{-35}$ total absolute gradient there. Across the three displayed actions the expected logit derivative at the true law reaches 0.004552 for affinity and falls below $5\times10^{-17}$ for the corrected score. The original affinity kernel divides by group mass and requires positive represented probabilities. Setting unused logits to negative infinity produces an undefined zero-over-zero derivative in that kernel.

## A score that commutes with averaging the evidence

Choose the derivative $(q-r)/(2\sqrt q)$ on positive masses and integrate it with respect to $q$. This preserves a square-root dependence on the forecast and makes differences in score linear in the mean target. The result is the power $3/2$ member of the [Tsallis family](https://doi.org/10.1007/s40300-014-0039-y), up to scale and a target-only term,

$$S(q,r)=q^{3/2}/3-r\sqrt q.$$

The usual [transformation and aggregation principle](https://doi.org/10.5194/ascmo-11-23-2025) applies to the prefix partitions. The contribution here is the explicit reversal in a visual writing decision, the corrected training implementation and an error bound for a second view. The scoring family itself is established.

If $\mathbb E[T\mid\text{visual history}]=P$, then $\mathbb E[r]=p$. No independence assumption is needed. For each slot, including a zero mass,

$$
\mathbb E[S(q,r)-S(p,r)]
=\tfrac13(\sqrt q-\sqrt p)^2(\sqrt q+2\sqrt p)
\ge (q-p)^2/4 .
$$

Let $\Delta$ be this expected excess summed over all slots and divided by four. The complete resolution contains every action, including the stops. Thus $\Delta$ controls individual actions even when all shorter prefixes coincide. **calibrated_complete** proves that on positive action laws the added likelihood retains the unique optimum. The auxiliary inequality also holds on the boundary. Implementation adds $2r^{3/2}/3$ to make each loss nonnegative. Its derivative is unchanged.

The teacher can be wrong. Put $m=\mathbb E[r]$, $E=\tfrac14\sum_{\ell,g}|m-p|^{3/2}$ and now take $\Delta$ under that actual teacher. The theorem **total_robust** gives

$$
\sum_{\ell,g}(q-p)^2 \le 32(\Delta+E).
$$

Reversing a pair with true gap $d>0$ requires at least $d^2/2$ squared displacement across those two coordinates. Hence $64(\Delta+E)<d^2$ preserves its order (**keep_winner**). These are conditional claims. A teacher that reads the original text may have information missing from the image. The training setup does not assume that it satisfies the mean condition on real examples.

The [training kernel](../../../equisymbol/visual_dialogue/proper_prediction.py) forms the group derivative times group mass, distributes it by conditional action shares and centres the result through softmax. It uses no new parameters or inference steps. [Checks](../../../tests/test_fair_ink.py) compare its pullback with ordinary differentiation on small and full alphabets, test underflow handling and verify training across an interrupted optimizer step. The theorem concerns population loss. Whether a finite neural reader gives better replies requires its own comparison.
