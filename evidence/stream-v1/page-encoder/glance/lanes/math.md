# A decision before the final view

Let $p_r(i)$ be the probability of returning interval $i$ when the first group starts at offset $r$. These distributions have the same support. They refer to the same original ink at any particular address. A four-view reader chooses the largest sum of these probabilities. Addition makes the choice invariant to a cyclic renumbering of the initial offset in exact arithmetic. Agreement between different passages or between different glyph renderings does not follow.

For a set of correct locations $G$, write $a,b,c,d$ for the four probabilities assigned to $G$. Pairing opposite phases gives

$$
(ac)(bd) \le \left( \frac{a+b+c+d}{4} \right)^4.
$$

For positive masses the negative log likelihood of the mixture is therefore no greater than the mean of the four negative log likelihoods. A uniform random lane gives that mean in expectation at fixed weights. Training without replacement balances the phases over blocks of four updates. Later weights depend on earlier updates. This calculation alone says nothing about an improvement on unseen questions, the single standard phase, or the accuracy of the most probable interval.

## Exact stopping rule

Suppose the first three views have accumulated mass $x_i$ on each legal interval. For a tie, prefer the smaller original index (first start, then length). The fourth view can be any probability distribution on the same addresses. The current answer $i$ is guaranteed to remain first if and only if every $j\ne i$ satisfies

$$
 x_i>x_j+1 \quad\text{or}\quad (x_i=x_j+1\ \text{and}\ i<j).
$$

Sufficiency follows because the last view can add at most one to a rival and cannot subtract from $i$. For necessity put the whole final probability at the rival that violates the condition. This shows the test is sharp for the stated uncertainty set. A known restriction on the last view can permit more stopping. After only two votes even a full two-vote gap can be tied by the remaining votes, so one cannot guarantee a strict winner with two or more legal alternatives by this argument.

With bounded errors $e_i$ on accumulated masses, strict separation follows when the measured gap to every rival exceeds $1+e_i+e_j$. The implementation discards the equality case and uses a $10^{-10}$ numerical allowance. It checks every proposed exit against all four evaluated views. This floating-point replay supplies an empirical check. A machine-wide error bound for the neural network is outside the proof.

An early stop certifies the interval, hence its glyphs, source coordinates and protected boundary code. It cannot supply the complete four-view confidence. Reporting a three-view confidence as a four-view probability would be incorrect.

[Seven Lean statements](../../../../../research/formal/StreamLanes.lean) · [Lean 4.12 scoped axiom output](axioms.txt) · [Model and numerical check](../../../../../radial/stream_lanes.py)
