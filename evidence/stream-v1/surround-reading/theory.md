# How much contrast can one recover from a patch grid?

[Reader](method.md) · [Lean proof](../../../research/formal/SurroundReading.lean) · [Kernel audit](proof.json)

Assume a known coverage $h_i$ of each patch in a nonempty neighbourhood. One coordinate of the field obeys
$x_i=b+h_i d+e_i$. The scalar background $b$ is unrestricted. Allow any signal and error satisfying $d^2+\sum_i e_i^2\le 1$. Errors need not be independent or centred. Set $v_i=h_i-\bar h$ and $D=1+\sum_i v_i^2$.

The exact minimax squared error of estimating $d$ from the whole local observation is

$$
\inf_f \sup_{b,d,e} (f(x)-d)^2 = \frac{1}{D}.
$$

This is a deterministic estimation result. No model of the distribution of answers appears in it.

**Upper bound.** Take $\hat d=\sum_i v_i x_i/D$. A spatially constant offset contributes zero. The scaled error is $\sum_i v_i e_i-d$. Cauchy–Schwarz bounds its square by $D(\sum_i e_i^2+d^2)$. The formal proof completes a sum of squares instead. The estimator attains error at most $1/D$ in squared units. See *uniform_irrelevant*, *error_identity*, *orthogonal_remnant* and *guarantee*.

**Attainment against any estimator.** Choose $d=\pm1/\sqrt{D}$, $b=-\bar h d$ and $e_i=-v_i d$. Both worlds have unit budget and produce exactly the same all-zero field. Every rule, linear or otherwise, has a single output there. At least one of its two squared errors is at least $1/D$. See *ambiguity* and *no_estimator_improves*. Together with the upper bound these statements prove the equality without any issue of attaining a supremum.

**Implementation.** The fitted pair $(\hat b,\hat d)=(\bar x-\bar h\hat d,\hat d)$ also minimises
$d^2+\sum_i(x_i-b-h_i d)^2$ for every observed field. For a competing pair $(b',d')$ the exact excess is
$(d'-\hat d)^2+\sum_i((b'-\hat b)+h_i(d'-\hat d))^2$.
This follows from two normal equations. The same calculation applies separately to every coordinate. The two filters need only the neighbourhood average and a single coverage-weighted sum. See *background_equation*, *contrast_equation*, *exact_excess* and *minimises*.

When all patches have identical coverage, $D=1$ and the estimate of contrast vanishes. More distinct coverage levels can increase $D$. Finer grids are valuable insofar as they increase the variation in coverage at an acceptable cost. A grid of learned patch features can depart from the mixture law because a transformer already shares information between sites. Neither the real-arithmetic proof nor a numerical test of its formulas establishes the effect on question answering. We therefore compare the filter against several controls with the same candidate boxes and the same training decisions.
