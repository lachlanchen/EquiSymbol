# Changing a large number of directions with one gain per coordinate

[Experiment](protocol.md) · [Lean 4.12 source](../../../research/formal/ReadingGain.lean) · [Machine checks](proof.json)

## A fixed component in the old direction

The block divides its input by a root mean square with a small stabiliser. It then multiplies coordinate $i$ by $g_i$ before several projections. Think of $g_i^2$ as the share of squared gain spent on that coordinate, up to a common factor. An update might make every channel stronger. We remove this degree of freedom from each of the twenty gain vectors.

For any nonzero vector $g$, put $p_i=g_i^2/\lVert g\rVert^2$. During training set $u_i=\tanh(10z_i)$. All the results below also hold for arbitrary $u_i\in[-1,1]$. Define

$$
m=\sum_i p_i u_i,\qquad d_i=0.1g_i(u_i-m),\qquad g'_i=g_i+d_i .
$$

* `bearing` gives $\langle g,d\rangle=0$. In particular a common proposal has no effect. Any first-order change that would just multiply the whole gain vector has been removed.
* `variance` and `allowance` give
  $$
  \lVert g'\rVert^2=\lVert g\rVert^2+\lVert d\rVert^2
    =\lVert g\rVert^2[1+0.01\,\mathrm{Var}_p(u)]\leq 1.01\lVert g\rVert^2.
  $$
* `factors` places each new multiplier in $[0.8,1.2]$ times its old value. A zero stays zero. Negative gains keep their sign.

These statements concern real arithmetic before storage. We measure the actual gains after rounding separately. Squared gain norm is the expected energy of the output **if** the input coordinates have unit second moment. We make no such assumption about actual hidden states. In particular this calculation cannot bound attention changes or prevent a lost answer.

## What can a low rank match?

Let $W$ stack all linear maps receiving that normalisation and consider $B=W\,\mathrm{diag}(d)$, the difference seen by the next linear layer on a common input. Below, $d$ can also be the **actual stored change**. Set

$$
G=B^\top B,\qquad E=\lVert B\rVert_F^2,\qquad H=\lVert G\rVert_F^2.
$$

For any competing matrix $A$ with row space contained in a subspace with $r$ orthonormal basis vectors, the squared error $L=\lVert B-A\rVert_F^2$ obeys

$$
\bigl(\max(0,E-L)\bigr)^2\le r H.
$$

Here is the reason. Write $P$ for projection onto that row subspace. The closest admissible row to each row of $B$ is its projection. Summing this statement gives $E-L\le \langle P,G\rangle_F$. Now $\lVert P\rVert_F^2=r$, so the result follows from Cauchy–Schwarz. The proof in `rank_bound` starts with a finite orthonormal representation of the competing rows. It constructs the projection, proves the distance comparison and derives the bound by finite sums. The choice of a basis of an abstract rank-$r$ row space is ordinary linear algebra outside that statement.

If $B\ne0$, set $R=E^2/H$, the participation ratio of the squared singular values. The relative squared error is at least $\max(0,1-\sqrt{r/R})$. For instance $R=512$ would require any rank-32 approximation to lose at least 75% of this local operator's squared norm in residual error. That example illustrates the scale of the bound. The experiment uses the energies of the fitted update. Forming the Gram matrix needs no singular value decomposition.

This distinction matters for interpreting parameter counts. Gains can move many columns at once. They cannot freely choose the direction of any one column. A low-rank update can instead rotate a column into a new direction. The bound applies to approximating a specific local difference with the same input. It gives neither a lower bound on the rank needed to answer a question nor an ordering of two trained readers. The earlier adaptation touched a different selection of projections.
