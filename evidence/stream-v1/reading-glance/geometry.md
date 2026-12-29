# Which rows are worth magnifying?

[Policy](protocol.md) · [Planner](../../../equisymbol/document_eye/glance.py) · [Exhaustive checks](../../../tests/test_document_eye_glance.py) · [Proofs](../../../research/formal/ReadingGlance.lean) · [Lean audit](kernel.json)

A document can place a short answer in two distant rows. A crop spanning both wastes positions on the rows in between. Cropping each high-scoring letter separately discards neighbouring words. The planner uses up to seven vertical bands, each with its own magnification. Each band can move left or right. Its height on the final camera sheet costs an integer number of slots.

## A tractable objective

Fix a question and a photograph. Let $p_i$ be the conditional probability that site $i$ is part of the answer. Let $r_i(V)\in[0,1]$ be the resolution weight of the site under plan $V$, zero if the rectangle and its guard region do not fit. Score the plan by the expected sum of these weights on the true answer. This equals $\sum_i p_i r_i(V)$ even for two letters that always occur together. It favours making more answer sites legible. A complete semantic answer may require a conjunction that this score cannot represent.

At source pitch $u$ the displayed height of a mark of height $h$ is nominally $64h/u$. The resolution weight is $\min(1,64h/(24u))^2$. The fixed height scale is a design choice. The measurement uses the integer source extent. Clipped borders may change the final displayed size by a pixel.

## From nested rectangles to a one-dimensional recursion

Fix pitch and cost. A vote from a protected source rectangle $[a,b]\times[c,d]$ applies precisely when the upper left of the viewing window lies in $[b-16u,a]\times[d-2ku,c]$. Round the lower endpoints up to the lattice and the upper endpoints down. Empty intervals cannot vote. Four signed corner updates and two cumulative sums tabulate all legal origins. The updates use integer units of $2^{-20}$. At a given vertical start, only the most profitable horizontal placement is needed, since the non-overlap rule refers exclusively to rows. This rule can exclude useful side-by-side crops.

Sort retained windows by increasing clipped bottom. Write $m(j)$ for the number ending by the top of window $j$, so $m(j)<j$. For a budget $s$ and a prefix ending at $j$, the optimum is

$$
D(s,j)=\max\{D(s,j-1),\ v_j+D(s-k_j,m(j))\}.
$$

Omit the second branch if the band is too expensive. The initial value is zero. For each $s$, the implementation computes all second branches from smaller budgets, then one prefix maximum. It backtracks from the first prefix attaining each value. With $N$ sites, $C$ pitch and cost combinations, $G$ total grid origins and $M$ retained rows, the work is $O(CN+G+M\log M+7M)$. Only one grid and the row tables need remain in memory. Bands have disjoint vertical supports, so no site receives two votes within a plan. The area tie-break adds at most $W H$ to the plan total. Multiplication by $W H+1$ therefore protects each integer score unit. The maximum combined total is below $2^{60}$ under the accepted page and stream bounds.

## What the proof covers

The Lean file gives the two-dimensional vote identity, attainability and optimality of the recursion over the finite candidate list, and the area tie-break. For estimates $q_i$ and per-site rounding error at most $\epsilon$, the true score loss of a rounded maximizer $\hat V$ relative to any competitor $V$ obeys

$$
\sum_i p_i[r_i(V)-r_i(\hat V)]
 \le \sum_i |p_i-q_i| + 2N\epsilon .
$$

One charge for calibration suffices, since the **difference** of the two bounded weights is in $[-1,1]$. For nearest rounding in exact arithmetic, $N\le8192$ and $\epsilon=2^{-21}$ give a rounding term of at most $1/128$ of one site. The bound assumes the stated per-site error. It does not verify Python floating-point arithmetic, the detector, calibration, or the writer. The executable checks compare every horizontal optimum and every feasible subset in six small problems with the planner. A separate two-region example compares the resulting colour pixels.

Run `python -m research.check_stream_theory ReadingGlance` with Lean 4.12 and the existing mathlib installation. The scoped check covers ten theorems.
