# Stability of a predicted region

[Layer and measurement](method.md) · [Lean 4 source](../../../research/formal/AnswerRegion.lean) · [Checked declarations](proof.json)

A patch of the photograph can take two roles, inside or outside the area the reader proposes to inspect. For local field $b$ write
$$T_b(p)_i=\sigma\left(b_i+\tfrac38\sum_{j\in N_i}(2p_j-1)\right).$$
The sets $N_i$ can be arbitrary, including at boundaries. Each has at most four members. There is no training assumption.

**Theorem.** The system has one equilibrium $p^*(b)$ on any finite patch set. For any proposed solution $p$ and a second field $c$,
$$\|p-p^*(c)\|_\infty\ \leq\ 4\|p-T_b(p)\|_\infty + \|b-c\|_\infty.$$
Consequently a pixel whose patch probability differs from one half by more than this bound is classified identically by $p$ and by the exact equilibrium for $c$.

The proof begins with detailed balance. For occupation probability $p$ and signed drive $x$, the equality of the two flows $(1-p)e^x=p$ gives the sigmoid. The derivative is at most one quarter since $(e^x-1)^2\geq0$. A change of at most $\epsilon$ in all neighbours changes the drive by at most $3\epsilon$ and the resulting probability by at most $3\epsilon/4$. Banach's fixed point theorem gives existence, uniqueness and the factor four multiplying the residual. A field change has the additional one-quarter derivative factor. This gives the coefficient one on the field difference and the threshold claim.

All eleven declarations were checked in Lean 4.12. They apply to real arithmetic. A numerical residual computed in a machine format needs a bound on the rounding error before it can certify an implementation. The experiment reports the residual, the margin and a numerical tolerance as diagnostics. Agreement with a human annotation remains a separate test.
