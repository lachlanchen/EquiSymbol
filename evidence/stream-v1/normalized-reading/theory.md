# Compressing the visible part of a residual update

[Protocol](protocol.md) · [Equations in Lean](../../../research/formal/StreamNormalization.lean) · [Moments and solver](../../../research/normalized_reading/project.py) · [Branch replay](../../../research/normalized_reading/calibrate.py)

Two changes to a hidden vector can have the same Euclidean length and very different effects on reading. An equal offset on every channel disappears completely under layer normalization. A small change orthogonal to the constant vector can matter when the initial channel variance is low.

## A bound computable before choosing a replacement

Let $P$ subtract the channel mean in dimension $d$. Write $z$ for the teacher's sum of the residual and the branch update. Let $e$ be the change induced by replacing the branch on the same input. At a strictly positive normalization constant $\epsilon$, set

$$
a^2=\|Pz\|^2/d+\epsilon,\qquad b^2=\|P(z+e)\|^2/d+\epsilon .
$$

Both square roots are positive. Add a constant coordinate $\sqrt{d\epsilon}$ to each centered vector and divide by $a$ and $b$, respectively. The resulting $u,v$ each have squared norm $d$. Their squared distance $s$ is at most $4d$. The quantity $D=\|Pe\|^2$ equals $\|au-bv\|^2=ab s+d(a-b)^2$. Consequently

$$
4D-a^2s=(4d-s)(a-b)^2 + (b^2+2ab)s\ge0 .
$$

Set the gain of the extra coordinate to zero. Theorem `post` gives, for the actual gain $\gamma$ and any common offset of the learned normalization,

$$
\|\mathrm{LN}(z+e)-\mathrm{LN}(z)\|^2
\le 4\|\gamma\|_\infty^2\,\frac{\|Pe\|^2}{a^2}.
$$

The right side needs the teacher's variance only. The same moments can therefore be used to compare multiple replacements. A centered error parallel to the old response may still have little effect. The bound can be loose.

## What the fitted correction minimizes

Give each nonpadding position weight $w_i$ proportional to $a_i^{-2}$, normalized to sum to one. Write the input to the final linear projection as $x$, with mean $\mu$ under these weights. For retained indices $J$ form rows $X_i=(x_i-\mu)_J$. For deleted indices $D$ use the response $y_i=PW_D(x_i-\mu)_D$. The intercept absorbs the removed mean and compensates for the fitted correction on the retained mean. At zero correction, deleting just one group costs exactly the variance trace used for ranking. Joint deletion also involves cross terms, so ranking alone has no guarantee of finding an optimal subset.

For each response channel minimize $R(\theta)=\sum_i w_i(X_i\theta-y_i)^2+\lambda\|\theta\|^2$. At a solution of the normal equations, every perturbation $\delta$ satisfies

$$
R(\theta+\delta)-R(\theta)=\sum_i w_i(X_i\delta)^2+\lambda\|\delta\|^2.
$$

Theorems `improvement` and `optimum` establish this identity and the implied lower bound. With $\lambda>0$ the solution is unique. Since the response sums to zero across channels, so does the optimal correction. Summing the single-channel objectives then recovers the centered weighted error and penalty. In particular, the regularized error of the fitted solution is at most the unpenalized error of mean compensation. This compares upper bounds on one layer. A smaller bound does not imply a smaller error after normalization, let alone a better answer. We measure both.

The [kernel check](axioms.json) covers the real-arithmetic statements. Reproduce it with `python -m research.check_stream_theory StreamNormalization` using Lean 4.12 and the existing mathlib build. The implementation checks the equations in double precision, copies weights into the inference precision, and measures both the isolated branch change and the whole model on the following 128 training minibatches. The [fixtures](../../../tests/test_normalized_reading.py) also solve the ridge problem in sample space and compare independently computed outputs, including zero-variance directions, padding and tied head scores.
