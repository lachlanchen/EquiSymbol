# What can a predicted visual representation tell us about a region?

[Experiment](protocol.md) · [Proof](../../../research/formal/VisualQuote.lean) · [Lean 4.12 checks](proof.json)

A reader that returns a piece of a page has to recover **where** the answer was printed. Consider two locations with identical visual states. Moving all the target weight from one to the other leaves the mean representation unchanged. The predicted region can lose the entire target even at zero prediction error. This is the two-cell example in `indistinguishable`.

### An error bound for two competing rectangles

Index the merged page cells by $i$. Let $X_i$ be the visible vector at cell $i$, $t$ the teacher distribution and $p$ the prediction. Write $\mu(q)=\sum_i q_i X_i$. Suppose $A$ maximizes the mass under $p$ among admissible rectangles. For any rival $B$, including a teacher-optimal one, put $d_i=1_B(i)-1_A(i)$. The selection implies $\sum_i p_i d_i\leq0$.

For **any** witness vector $v$, compute the residual $r_i=d_i-v^\top X_i$ and its range $R=\max r_i-\min r_i$. Then

$$
 t(B)-t(A)\le v^\top(\mu(t)-\mu(p))+R.
$$

Subtract the two means of $d$. The linear part gives the first term. The two residual averages lie in the same interval, whose width is $R$. A common offset has no cost. For every real $s>0$, the squared norm of $v-s(\mu(t)-\mu(p))$ gives

$$
 2s\{t(B)-t(A)-R\}\le\Vert v\Vert^2+s^2 D L,
 \qquad L=D^{-1}\Vert\mu(t)-\mu(p)\Vert^2.
$$

Here $D=2048$ in the reader. This is the loss of the individual presentation before averaging the batch, expressed over real numbers. Small error can control the loss of evidence when the visual features separate the competing **regions** with a modest witness norm and residual range. The argument needs no reconstruction of the complete location distribution. With perfectly repeated states, the residual can account for the entire error. Position-sensitive representations and direct location supervision therefore have a concrete role to test.

The [eight checked statements](proof.json) cover the finite sums, the choice inequality, the quadratic bound and the counterexample. The idealized teacher weights average over answer pieces. They can differ from the fraction of printed character area in a rounded crop. The bound applies to teacher mass, with no guarantee about that area, the truth of an answer, or the accuracy of the written response. The two-question test measures area separately.
