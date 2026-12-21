# What information can a generated mark return to the eye?

[Formal statements](../../../research/formal/GlyphReentry.lean) · [Kernel audit](proof.json)

A writer answers a question with a strip of glyphs. A second process selects a rectangle on the page. When could it help to show this process the reply? Consider the information available *at the point where the rectangle is selected*. A full model with the original input and unlimited computation could always compute its own deterministic answer. A small decision layer seeing a compressed map of the page may have lost the distinctions used by the writer.

## A condition for a strict improvement

Fix the retained representation, including every part of the photograph available to the selector. Think of all cases that share it. Let $t$ denote the unknown desired region and $g$ the recorded writing. Write $w(g,t)$ for their conditional joint mass, without conditioning on a correct transcription. Let $u(a,t)$ be the credit for returning crop $a$. For example, credit may be one if the intersection covers at least half the union. Many crops can succeed.

Define $V_g(a)=\sum_t w(g,t)u(a,t)$. Let $a_0$ be a common action maximising $\sum_g V_g(a)$, and let $p(g)$ maximise $V_g$. Then

$$
\Delta = \sum_g \left(V_g(p(g))-V_g(a_0)\right) \geq 0.
$$

**Equality holds exactly when the same crop $a_0$ is optimal for every possible reply.** Each term is nonnegative. One strict preference for a different crop gives positive gain. A reply with zero probability gives no gain, and changing the optimal action across a tie gives no gain. The results are formalised in `strict_iff` and `common_iff`.

Two consequences limit what we can claim. If $g$ is a deterministic rendering of the retained representation, only one term can be nonzero. There is then no possible improvement over the best common crop. Even stochastic writing cannot help if its variability merely scales all the utilities without changing their order. A practical gain over a particular algorithm could still come from learning a better decision rule on information already present.

## What survives approximation?

Suppose the fitted rule maximises $H_g$. For each $g$ bound the error in **differences** between any pair of actions by $\epsilon_g$. The gain over $a_0$ is at least $\Delta-\sum_g\epsilon_g$. To see this, compare the fitted choice to $p(g)$ in the two score systems. Its deficit in $H_g$ is at most zero. Any common additive offset cancels.

If the only error is replacing $w$ by $z$, an upper bound on the contrast error for $i,j$ is

$$
\sum_t |w(g,t)-z(g,t)|\,|u(i,t)-u(j,t)|.
$$

With binary overlap credit, every target that would give both crops the same grade disappears from this bound. Training a reader to recognise the right script or the right page can leave its location decisions unchanged.

## A rule for combining evidence

The [normalisation model of visual attention](https://pmc.ncbi.nlm.nih.gov/articles/PMC2752446/) motivates gain modulation followed by competition. A simple [thermodynamic account of binding](https://casegroup.rutgers.edu/lnotes/ccb488/binding.pdf) supplies a useful constraint. Let one free site with probability $f$ admit at most one of several occupants. For nonnegative activities $b_i$ and affinities $e_i$ the equilibrium masses $m_i=f b_i e_i$ must obey $f+\sum_i m_i=1$. With $Z=\sum_i b_i e_i>0$, this gives $f(1+Z)=1$ and conditional occupancy $m_i/(1-f)=b_i e_i/Z$. In the reading model, the competitors are proposed regions. Use ordinary real scores and exponentiate their sum after subtracting the largest score. This makes the scale of the products immaterial. It does not assume a physiological mechanism or independent sources of evidence.

If $b$ already sums to one and the credit of region $i$ is $u_i$, the change in expected credit is

$$
\sum_i \frac{b_i e_i}{Z}u_i - \sum_i b_i u_i
= \frac{\sum_i b_i(e_i-Z)u_i}{Z}.
$$

A constant affinity leaves every probability unchanged. A wrong word can give more weight to distractors and **reduce** expected credit. This identity describes the distribution, whereas the final decision uses a single crop. The empirical tests must measure that decision directly and retain wrong answers.

All 17 statements were checked by Lean 4.12 with Mathlib. The decision results hold for finite alphabets, general utility tables and real arithmetic. They make no calibration or numerical-precision claim about a neural network.
