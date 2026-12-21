# The price of looking closer

[Fixed protocol](protocol.md) · [Selector](../../../equisymbol/optimal_view.py) · [Proofs](../../../research/formal/ViewBudget.lean) · [Kernel output](proof.json)

Let $I$ be the $N$ sites in the first visual grid. Let $p$ be a probability distribution on these sites. Consider an experiment in which a site is sampled from $p$ and read at the density assigned to that site. An overview spends $B>0$ spatial samples uniformly, a second view spends $C>0$ on a nonempty set $R$. Write $t=C/B$ and $k=|R|$. The proportion of the total samples assigned to site $i$ is

$$q_R(i)=\frac{1+(tN/k)\mathbf{1}_{i\in R}}{N(1+t)}.$$

The numerator sums to $N+tN$, so $q_R$ is a positive probability distribution. The chosen image can still lack information. Sampling a blurred word more often need not improve its legibility.

## Derivation

The expected log sampling density increases by

$$U_p(R)=\sum_{i\in R}p_i\log(1+tN/k).$$

Substituting $q_R$ into relative entropy gives

$$D(p\Vert q_R)+U_p(R)=\sum_i p_i\log p_i+\log[N(1+t)].$$

The right hand side is independent of $R$. This identifies the decision with an information projection onto a family of physical allocations. At equal area only the covered probability matters. Searching across areas changes what the same predictor recommends. For example, if half the field mass lies on one quarter of a line and the remainder is spread across the rest of that line, keeping the whole line can be preferable to enlarging the most likely word. We compare the choices on real questions, keeping the vision processor and the number of images fixed.

## Discreteness

The implementation first normalises the supplied binary64 weights in exact rational arithmetic. It distributes $Q=2^{32}$ units by flooring each scaled weight and giving one unit to each of the largest remainders until the total is $Q$. Each site changes by at most $1/Q$. Every rectangle mass changes by at most $N/Q$. Each positive log factor is rounded down in units of $2^{-20}$ using an outward-widened decimal interval. An unresolved integer boundary raises an error. With $N\le384$ and $t=4/3$, the largest unrounded log is less than seven. The unsigned score numerator therefore fits in a signed 64-bit integer. A summed-area table gives the exact integer mass of each candidate.

The error for any one score is at most $\epsilon=7N/Q+2^{-20}$. The exact score of a maximiser of the integer product falls short of the best real score by at most $2\epsilon$, less than $3.16\times10^{-6}$ nats. If its rounded score exceeds every other rounded score by strictly more than $2\epsilon$, the choice also wins strictly under the real objective. A tied integer decision provides no such certificate. The Lean statements cover the distribution, the information identity, equal areas and error implications. They take the stated error bounds as hypotheses. The Python arithmetic, renderer and physical reader are checked separately. No bound on language accuracy follows from a bound on this allocation objective.
