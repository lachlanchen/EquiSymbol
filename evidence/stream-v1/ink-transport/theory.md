# Predicting a change in log odds from a change in the way we read

[Study design](protocol.md) · [Lean source](../../../research/formal/InkTransport.lean)

### Which errors should matter?

Suppose two readers disagree about the next drawing. They may differ in many representation coordinates but rank all possible drawings exactly alike. Even the energy of every drawing can move together without changing the probabilities. We use *differences* of energies. For a legal action $a$ the frozen classifier has row $m_a$. At temperature one its log odds against action $b$ are $(m_a-m_b)h$ for column state $h$. This is the log probability ratio of two states in a Gibbs law with energies $-m_ah$ and $-m_bh$. Only differences have physical significance in that analogy.

Let $\pi$ be half the uniform law on available actions and half the frequency of training targets, counting each stop. Take the conditional means $\mu_g$ of the classifier rows in each group of paths that draw the same first $k$ events. Choose $k$ uniformly among $1,2,4,\infty$. Draw two groups independently according to the distribution induced by $\pi$. For state error $e$, half the mean squared difference in group scores is
$$
  \tfrac12 \mathbb{E}\left[\{(\mu_g-\mu_{g'}) e\}^2\right]=e^\top G e,\qquad
  G=\tfrac14\sum_k \operatorname{Cov}_{g|k}(\mu_g).
$$
All expectations concern scores, not pooled probabilities. The finest scale includes every pair of actions with positive weight. Before adding a numerical ridge, zero error therefore means that **all** log odds agree. This construction generalises to any visible alphabet with positive masses. It gives no guarantee of a correct answer when the typed reader itself fails.

### A rank budget

For fitting use rows $x_i$ and residual targets $d_i=t_i-x_i$. Normalise the history weights $w_i$ to sum to one. Denote weighted means by bars and weighted centred second moments by $S$. The best intercept at every slope $B$ is $\bar d-\bar x B$. Take $A=S_{xx}+\lambda I$ and $C=S_{xd}$. The full slope minimises
$$
  \mathrm{tr}\,\big[G(S_{dd}-C^\top B-B^\top C+B^\top A B)\big].
$$
Here $G$ is the metric with the small ridge specified in the design. Use $G=I$ in the State comparison. Let $LL^\top=A,\ RR^\top=G$ be Cholesky factorisations with positive diagonals. With $M=L^{-1}CR$ and $Z=L^\top BR$, the objective is exactly
$$
  \mathrm{tr}(G S_{dd})-\|M\|_F^2+\|Z-M\|_F^2 .
$$
Both changes of coordinates preserve rank. Use the best rank-fourteen approximation to $M$ and undo the changes of coordinates by triangular solves. For $M=P\Sigma Q^\top$ a pair of factors is
$$
 U=L^{-\top}P_{14}\Sigma_{14}^{1/2},\qquad
 V=\Sigma_{14}^{1/2} Q_{14}^\top R^{-1}.
$$

The fitted reduction of the objective is $\sum_{i\le14}\sigma_i^2$. This is an exact benchmark for solver error. It is also an upper bound on the gain of **any** map of the declared rank for this criterion. For a proof, rotate to singular coordinates. Every competing prediction has rows lying in the span of at most fourteen orthonormal directions. Let $a_i$ denote the sum of their squared entries in coordinate $i$. Then $0\le a_i\le1$ and $\sum a_i\le14$. The squared error in row $i$ is at least $\sigma_i^2(1-a_i)$. Filling this budget on the largest squared singular values gives the lower bound, attained by the truncated diagonal. This argument concerns representation error with a fixed metric. A low objective value never replaces generating and checking the entire response.

### Scope

The model sees the preceding marks of the true answer when the states are collected. Free writing has no such help. A change of the first stroke may lead to a different history at all later positions. The paired targets come from the same backbone, with the same other image, and are dependent. This method transfers information from a typed view to a visual one. It requires neither that view nor the training examples in service.

### What Lean checks

The [kernel record](proof.json) covers 22 results. In particular, `energy_eq` rewrites the pairwise quantity as a variance and `energy_zero_iff` checks its zero set for every finite positive law. To state the regression result without a numerical eigensolver inside the logic we provide a certificate. In the notation of `Frame`, the design contains

* the centred rows $(x_i-\bar x)L^{-\top}P$ and the additional rows $\sqrt{\lambda} L^{-\top}P$,
* targets $(d_i-\bar d)RQ$ and zeros,
* weights $w_i$ on the examples, unit weights on the ridge rows and an intercept feature equal to one on the examples and zero on the ridge rows.

The certificate requires weighted orthonormal columns, weighted centring against the intercept and a diagonal cross moment. These follow respectively from the Cholesky identity, centring and the singular decomposition above. The arrays are indexed by feature first in the declaration. Lean checks the quadratic identity for **every** set of arrays satisfying the certificate, including the intercept cost. `rank_optimum` proves a lower bound against every competing orthonormal row basis and all mixing coefficients, and proves its attainment by the retained coordinates. Every matrix of rank at most fourteen admits such a representation by taking a basis of its row space. `energy_reduction` gives the exact gain. The ordinary linear algebra that constructs such bases and the numerical decompositions on the device are outside this formal claim. We therefore also check the actual moments and the objective numerically.
