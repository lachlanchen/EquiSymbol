# A ten-vote population can split a tie but cannot reverse a strict order

[Lean proof](../../../research/formal/TenVotes.lean) · [Twelve kernel checks](ten-proof.json) · [Question and endpoints](protocol.md) · [Three-action reversal](geometry.md)

The constructed reversal uses a narrow margin. Before fitting any of the four photographic readers or reading the empirical annotations, we predict **zero histories with all original modes displaced** in the ten-annotation population study. This prediction concerns the constant, perfectly calibrated conditional teacher used in that study and the optimization on the observed support. All original outcomes including displacement remain specified. The prediction makes no restriction on changes to trained neural network outputs.

Write $p_i,q_i$ for positive action masses, and let $u^2$ and $t^2$ be the smallest and largest $p_i/q_i$. Then $u\le1\le t$. At every nonempty group of any partition of the support the ratio of total masses lies between these same extremes. Its true mass $x$ is at least $1/10$. The coefficient from the expected affinity satisfies

$$
\tfrac45 \le c(x)/\sqrt{x}=\sqrt{x(0.6+0.4x)}+(1-x)\sqrt{0.4}\le 1.
$$

For the lower bound use $\sqrt{0.4}\ge0.63$ and $\sqrt{x(0.6+0.4x)}\ge0.17+0.63x$. Squaring the second inequality leaves a positive polynomial for $x\ge0.1$. The upper bound follows from the mean square inequality.

Define the marginal gain of each action as in the [optimizer](../../../research/fair_ink/oracle.py). Its regularisation contribution is between $0.4u$ and $0.5t$. At the two extreme ratios a stationarity gap at most $\epsilon$ therefore implies

$$
(t-u)(t+u-0.5)\le0.1u+\epsilon .
$$

Since $t+u-0.5\ge0.5+u$ and $u\le1$, the difference is at most $1/15+2\epsilon$. For $\epsilon\le10^{-10}$ we have $t/u<1.08$. Hence even the largest ratio between any two multiplicative corrections is below $1.08^2=1.1664$. Unequal counts with sum at most ten differ by a factor of at least $5/4$. The order of all strictly ordered observed actions must be preserved. This argument allows two originally tied actions to separate. It does not imply calibration.

The theorem **no_reversal** quantifies over every pair on a finite positive support. Its assumptions are four levels, a subset at each level containing the action, positive integer counts totalling at most ten, a positive forecast summing to one and the stated stationarity tolerance. The sets need not be nested. In a partition the theorem’s marginal expression follows by differentiating the expected score. The theorem checks the implication from those inequalities. It does not formalise differentiation of the training program.

The calculation uses real arithmetic. A measured binary64 residual remains a numerical check. A violation in the finite-population computation calls for checking the masses, partitions, likelihood scaling and derivative computation.
