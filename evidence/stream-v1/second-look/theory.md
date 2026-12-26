# What the second view can recover

[Lean source](../../../research/formal/ChangeField.lean) · [Checked dependencies](proof.json) · [Method](method.md)

Fix a page $x$. Pair it with a different question on the same source during learning. Let $Y_i$ indicate any change on scan line $i$, and let $p_i$ be its mean over possible partners given $x$. For any band $B$, the expected number of changed rows it covers is exactly $\sum_{i\in B}p_i$. The optimal band for that objective therefore depends only on probabilities predicted from the present image. Adjacent rows may be dependent. Eight-row pooling constrains the fitted approximation and may hide the position of a change within a group.

For the square-error diagnostic the expected error of predicting $z_i$ is $(z_i-p_i)^2$ plus irreducible partner variance. The optimisation uses binary cross entropy on the fractional targets. The squared-error decomposition applies to the forecast including the final quantisation step.

## Which error matters?

Let $A$ be an optimal band for $p$, and $B$ a band of the same height chosen using $z$. Let $L$ be the excess true coverage of $A$, and $G$ the excess predicted coverage of $B$. Both are nonnegative. For indicator vectors $a,b$ the exact identity and Cauchy–Schwarz give

$$
(L+G)^2 = \langle a-b,p-z\rangle^2
  \le 2(|A|-|A\cap B|)\,\|p-z\|_2^2 .
$$

An error on a row in both views cancels. With one-row windows, a tie at $(1/2,1/2)$ and actual coverage $(0,1)$ attain equality if the first row wins. The strict margin version also holds against any specified competing interval. When the right side for that competitor is smaller than the squared predicted lead, the chosen interval has the greater true coverage. Quantisation alone displaces each forecast by at most $1/(2\cdot65{,}535)$, giving a direct error budget for that step.

The result concerns expected visual change. A plate may show the relevant question perfectly while omitting the answer. The whole source therefore remains in the reader, and the decision on use depends on the independently written answers.
