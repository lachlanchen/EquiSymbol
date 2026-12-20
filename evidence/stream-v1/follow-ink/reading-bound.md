# What a change of question must do

[Lean source](../../../research/formal/FollowInk.lean) · [Nine checked statements](proof.json) · [Measurement](sight.md) · [Learning rule](method.md)

On a page, let $S$ contain every cell touched by the first answer piece. Let $w$ give the share of its visible area in each such cell. Write $p$ for the page distribution computed **before** the first decision. The spatial loss obeys

$$
D(w\Vert p) \geq -\log p(S).
$$

This follows by conditioning $p$ on $S$ and using the nonnegativity of relative entropy. If a maximum lies outside the $k$ occupied cells, its probability is at least $p(S)/k$. The mass of those $k$ cells can then be at most $k/(k+1)$. A spatial loss strictly below $\log(1+1/k)$ guarantees that **every** maximum hits the region. This threshold depends on typography, byte segmentation and patch size. A student can hit the region despite exceeding it.

Consider two questions with disjoint first-piece regions $S,T$, predictions $p,q$ and mean spatial loss $L$. If $p(S)-q(S)\leq\delta$, then $p(S)+q(T)\leq 1+\delta$. Bounding the product by the squared arithmetic mean gives

$$
L\geq-\log((1+\delta)/2).
$$

For a reader that always looks at the same place in the same way, this costs at least $\log 2$ nats. Any observed loss below that bound forces a redistribution of probability with the question. The same reasoning applies to both regions. A second consequence concerns the latent target. If the predicted feature $z$ never changes between distinct targets $u,v$, its mean squared error is at least $\lVert u-v\rVert^2/(4d)$ for feature dimension $d$. A midpoint attains this lower bound. These constraints motivated measuring both the probability map and the answer.

A high weight can point to the wrong text. Even a correctly located word may be spelled incorrectly or ignored by later layers. The [answer comparison](protocol.md) and the intervention turning off the residual are separate tests. The inequalities concern exact real probabilities. The evaluation checks them numerically on the recorded, renormalized distributions.

From the checkout, run `python research/check_stream_theory.py FollowInk` with Lean 4.12 and the pinned Mathlib checkout in the sibling ImagizedLanguageModel tree.
