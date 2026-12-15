# Checking an assignment and its sensitivity

Suppose $n$ different, nonempty, measured marks remain after removing exact anchors and their occupied columns. The $m$ remaining columns satisfy $m\ge n$. Let $A$ be the matrix of visual scores after multiplication by $Q=2^{20}$ and rounding to the nearest integer, ties to even. For a proposed injection $f$, its value is $S(f)=\sum_i A_{i,f(i)}$. No symbol names occur in $A$.

## Optimality

The [implementation](../../../../../../../radial/ilm/matching.py) returns integer row values $u_i$ and column prices $v_j$. Verify

$$
v_j\ge0,\qquad A_{ij}\le u_i+v_j,\qquad
S(f)=\sum_i u_i+\sum_j v_j.
$$

For any injection $g$ the first two inequalities give

$$
S(g)\le\sum_i u_i+\sum_i v_{g(i)}
\le\sum_i u_i+\sum_j v_j=S(f).
$$

This proof allows ties and unoccupied columns. The checker also verifies membership and distinctness of the chosen columns. An occupied exact anchor is an explicit constraint. The certificate concerns the remaining free assignment.

## The second best value

For two different rows $i,j$ draw a directed edge from $i$ to $j$ of cost $A_{i,f(i)}-A_{i,f(j)}$. For each unused column $b$ add an exit from $i$ of cost $A_{i,f(i)}-A_{i,b}$. Follow the edges that describe another assignment. Each changed row has one outgoing edge and at most one predecessor. A row retaining its original column cannot be used as the successor of a changed row. Thus the changes decompose into disjoint cycles and simple paths ending at unused columns.

Each such component alone is a feasible change. Optimality of $f$ makes its total cost nonnegative, even though individual edges may be negative. The total loss of any different assignment is the sum of its component costs. The smallest loss therefore equals the least cost of a single cycle of length at least two or a single path with an exit. If neither exists there is only one injection.

Compute shortest path distances $D_{ij}$ on the row graph with $D_{ii}=0$. A cycle of minimum cost can be found by minimizing one nontrivial edge $i\to j$ plus $D_{ji}$. A path can be found by minimizing $D_{ij}$ plus the cost of an exit at $j$. A repeated vertex adds a nonnegative cycle, which can be removed. These two minima give the gap $G$. The checker uses integer arithmetic. Scores are bounded by $2^{40}$ and there are at most 256 rows, so even two simple paths have total absolute cost at most $2^{50}$. The reserved sentinel $2^{58}$ exceeds all finite answers.

An independent [replay](../../../../../../../research/check_ilm_matching.py) forbids each selected edge in turn and solves the resulting rectangular assignment with a separate routine. Every different assignment omits at least one selected edge. The greatest value from this replay must equal $S(f)-G$. The [small tests](../../../../../../../tests/test_ilm_matching.py) also enumerate the list of injections directly.

## Stability

If $G>0$ and each input score in integer units changes by at most $\epsilon$, the gap to any competitor can fall by at most $2n\epsilon$. Hence $2n\epsilon<G$ preserves the winning assignment. In particular $G>n$ suffices to preserve it when undoing just the final rounding of $Q$ times the deployed scores. This does not bound errors incurred when computing the original features or quantizing the fitted matrix.

The guarantee is conditional on the same set of distinct rows and anchor constraints. A changed cut can alter that set. A correct optimum can still associate a picture with the wrong letter.
