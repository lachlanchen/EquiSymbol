# Adapting a language law to a visible prediction

Two models look at a page. The first measures one mark at a time, keeping several possible locations alive. The second predicts pieces of a sentence. Their boundaries differ. How much of the second prediction has to change to respect evidence from the first?

## A single correction

Let $q_t$ be the normalized language probabilities on an admissible set of strips, including stop. Discarding inadmissible strips and renormalizing is part of the definition of this control. Partition actions by $g(t)$, their first non-space mark with an indicator for a single leading space. Stop has a separate class. A lone space or a run starting with two spaces belongs to a residual class.

Let $h$ be the distribution of the next native drawing at the actual prefix. Collect $h(c)$ for an immediate nonspace mark, $h(\mathrm{end})$ for stop and $h(\mathrm{space}) h(c\mid\mathrm{space})$ for a nonspace mark following one space. The last term requires a real update through a space, including all locations that could have written it. These are disjoint cylinder events. Let $v_c$ be the corresponding probability only for represented classes. Set the residual class's allocation to zero. Unsupported starts, an end after a space, a second space and any unmapped native marks release their mass into the reserve $r=1-\sum_c v_c$.

For $b_c=\sum_{g(t)=c} q_t$, choose

$$p_t=q_t\left(r+\frac{v_{g(t)}}{b_{g(t)}}\right).$$

An empty class has no action to correct. A residual action receives $r q_t$. The lifted law has unit total, respects the new class marginals $r b_c+v_c$, and preserves every within-class odds ratio. It guides the start of a strip without claiming the rest of its marks are conditionally independent.

For any competing law $x$ with the same revised class masses, $\log(p_t/q_t)$ is constant within each class. Its expectations under $x$ and $p$ agree. Thus

$$D(x\Vert q) = D(x\Vert p) + D(p\Vert q).$$

In particular, when the reserve and admissible language masses are positive, the proposed correction minimizes divergence from the language law, including against competitors with some zero action probabilities. This is a local statement at a common prefix. It does not prescribe the globally best greedy answer.

## Keep a whole answer as the alternative

Give $q$ and $p$ prior weights one half for the **entire** answer. After each emitted strip multiply each weight by that expert's probability of the action, and normalize the weights for the next prediction. Both experts must read the same actual history. For any stopped action path the predictive factors telescope to $(Q+P)/2$, where $Q$ and $P$ are path probabilities. The identity survives summation over a finite set of paths that paint the same packet. A fixed finite answer admits only finitely many segmentations because each non-stop action paints one or more marks.

For either component assigning positive mass to that answer, the extra negative log probability is at most $\log 2$ nats for the entire answer. Mixing afresh at every position loses this guarantee. A length cap still creates a censored event. This bound neither requires nor implies that greedy decoding stops naturally or chooses a highest-probability surface. Exact enumeration of every tokenization is unnecessary for the online action update.

[Lean source](../../../research/formal/FirstMark.lean) · [Kernel check](kernel.json) · [Experimental question and data](protocol.md)

The formal results use real arithmetic and finite action and class sets. They cover regrouping, class mass, positivity, normalization, conditional odds, the divergence identity, nonnegativity, minimality, posterior path mass, summation over aliases and the one-bit bound. Numerical implementation, the optical front end and generation quality need separate checks.
