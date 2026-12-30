# How much could a previous question matter?

[Sixteen Lean results](../../../research/formal/TurnAttention.lean) · [axiom report](kernel.json) · [planned measurement](stability.md) · [reader](../../../equisymbol/turn_reader.py)

A follow-up about two people on a page can change when attention moves from one person to the other. It can also stay wrong no matter where the reader looks back. We can tell these two cases apart without running the network for every possible history.

## Condition on the pictures

Fix the current page and questions, including any preceding question in the input. Allow only the previous attention $p$ to vary. For a proposed visual reply $a$, let $w_a$ be its unnormalized score with the spatial mechanism disabled. If it quotes the page, let $K_a(j)>0$ be its displacement weight when the preceding focus is on mark $j$. A learned bank reply has $K_a=1$. Write $u$ for a uniform distribution on the $N$ page marks and put

$$
x_a(j)=w_a\frac{K_a(j)}{\sum_t u(t)K_a(t)}, \qquad S_a(p)=\sum_j p(j)x_a(j).
$$

All actions share their final normalization. A uniform prior therefore recovers the earlier scores exactly. Near the edge of the page, missing portions of a displacement band can change the mean of $K_a$. The denominator removes this advantage. The bank retains its original unnormalized weight even for nonuniform priors. Its normalized probability can still change.

## Test every prior with finitely many comparisons

All endpoints at a fixed start receive the same positive multiplier. Retain the best one there, resolving ties in the reader's order. A reply $a$ remains a maximizer for every $p$ if and only if $x_a(j)\geq x_b(j)$ for every other retained $b$ and every position $j$. Necessity follows by concentrating all mass at $j$. Sufficiency follows by averaging all the inequalities using the same weights $p(j)$. Strict domination keeps the winner with any tie rule. A negative difference supplies a position and a competing reply as a counterexample.

There are at most 13 interior boundaries for each of the two kernels. Their union divides the page into at most 27 regions with constant coefficients. The test takes at most 27 comparisons per challenger after constructing its coefficient rows. This is linear in page length at fixed resolution, even though the state space of attention distributions is continuous.

## Amount of change required

Let $d=x_a-x_b$ take values between $\ell$ and $h$. Subtracting $(\ell+h)/2$ from $d$ leaves the difference of two expectations unchanged. The triangle inequality gives

$$
\left|\sum_j(p(j)-q(j))d(j)\right|
\leq (h-\ell)\operatorname{TV}(p,q),
\qquad
\operatorname{TV}(p,q)=\tfrac12\sum_j |p(j)-q(j)|.
$$

With $g=S_a(p)-S_b(p)>0$, every change of size strictly less than $g/(h-\ell)$ preserves the ordering. A constant positive difference needs no bound. Moving $t$ units of mass from a mark attaining $h$ to a mark attaining $\ell$ lowers the margin by exactly $t(h-\ell)$ and costs $t$ in total variation, provided the first mark has that much mass. This explains when the pairwise bound is sharp. With less mass available at the extreme, the certificate can be conservative.

The proofs use finite real arrays. Computational checks use the saved float32 summaries, a float64 calculation and a separate band for nearly tied log scores. They condition on fixed visual features. A new preceding question can change those features as well as the attention distribution. A decisive position in this test may be unreachable by the trained reader. The test makes no assertion that an unchanged answer is correct.
