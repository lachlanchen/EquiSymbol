# The difference between fitting the line and getting both replies right

[Predeclared comparison](protocol.md) · [Lean 4.12 source](../../../research/formal/WritingSpan.lean) · [Eleven checked results](proof.json)

Let $X$ have one unit row per prompt. Each is the final prompt activation at the boundary between frozen and adapted layers. Take the mean off each column of $X$ and off the binary occupied-line target $y$. Fit the intercept by matching the two means. For the centred data set $e=Xw-y$ and $r=X^\top e+w$. At an arbitrary change $d$ define $h=Xd$. The loss increase satisfies

$$
\|e+h\|^2+\|w+d\|^2-\|e\|^2-\|w\|^2
=\|h\|^2+\|d+r\|^2-\|r\|^2 .
$$

Expanding the squares and using $\langle e,h\rangle+\langle w,d\rangle=\langle d,r\rangle$ gives the identity. The stationary solution is unique. At a numerical solution the total possible improvement for the centred problem is at most $\|r\|^2$. If the intercept was rounded as well, add the sample size times squared mean residual for the uncentred problem. These are training bounds in real arithmetic. Floating-point evaluations of the residual are diagnostics. Lean checks the expansion, zero-residual case and bound under the stated scalar normal-equation hypotheses.

### Losing the two-question credit

Consider the answers obtained by switching with the true training event on each of two requests. Call that the reference policy. A wrong branch need not cost an answer, and knowing this event need not make an answer correct. If the reference policy gets both right and forecasting loses the pair, at least one of the scores $x_i$ has absolute error at least $1/2$ against its event $y_i$. The indicator of this loss is therefore at most

$$
4\left((x_1-y_1)^2+(x_2-y_2)^2\right).
$$

The constant is sharp. A score of $1/2$ for a necessary change with true target one, followed by a correct score of zero for the other request, can lose the entire pair. The proof works for any predicate on the two decisions. It does not require independent questions. It makes no promise that the training event describes the right choice on a new page.

### When a change of threshold cannot help

Suppose only the rotated reader answers A correctly and only the original reader answers B correctly. Both answers are right exactly for thresholds $x_B \le t < x_A$. This interval exists precisely when the forecasts are ordered correctly. The greatest achievable minimum of the two signed margins is $(x_A-x_B)/2$, attained at their midpoint. A shared threshold can therefore fail even though every individual question has a correct response among the two readers. The paired analysis counts these opposed cases, including ties, at the original fixed threshold. It never deploys a per-pair cutoff. The stability lemma bounds changes at any one request by its distance to the threshold.

Recompute the independent axiom inventory from the repository root with the existing ILM Mathlib build.

```sh
python -m research.check_stream_theory WritingSpan
```
