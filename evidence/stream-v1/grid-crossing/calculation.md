# How a third coordinate changes a character decision

[Protocol](protocol.md) · [Implementation](../../../equisymbol/third_coordinate.py) · [Lean proofs](../../../research/formal/ThirdCoordinate.lean) · [Kernel check](kernel.json) · [Numerical checks](../../../tests/test_third_coordinate.py)

Suppose two likely rows and two likely columns identify four possible characters. A product law always gives the two diagonals the same product of probabilities. It cannot simultaneously favor the upper left over the upper right *and* the lower right over the lower left. Extra depth before those two predictions cannot remove the identity at a fixed frame. A factor depending on the row alone leaves it intact.

Let $d(i,j)$ take the bitwise exclusive OR of a seven-bit row and the padded six-bit column. Hold either input fixed and $d$ separates the other input. Thus each address on one diagonal of this rectangle differs from both addresses on the other. Choose higher factors for one diagonal. Its product increases relative to the other by the square of the factor ratio. Normalizing all cells together preserves that inequality. This freedom has limits. Each of 128 factors is shared by 64 distinct signs. An adjustment for one rectangle can change others. This construction reduces the number of learned weights required to permit dependence compared with one logit per sign, but does not represent every table.

## Normalizing during training

Let $H$ be the unscaled 128 by 128 Sylvester matrix. It has signed orthogonal rows of squared length 128. Let $A_i=H_i$ and $B_j=H_j$ for the crossed head. For the row control take $B_j$ to be all ones. In either case $A_{ik} B_{jk}=H_{d(i,j),k}$. A full sum has the short representation

$$
\sum_{i,j}p_i q_j F_{d(i,j)}
=\frac{1}{128}\sum_k
\left(\sum_i p_i A_{ik}\right)
\left(\sum_j q_j B_{jk}\right)
\left(\sum_r F_r H_{rk}\right).
$$

This follows by expanding the right side. Orthogonality cancels all terms except those with $r=d(i,j)$. The equalities require all addresses in the normalization even if the transcript contains one character. Only the three short projections and the needed target scores enter the training calculation. At inference the implementation searches all extension cells at frames whose extension gate can beat the best literal. These are different costs.

At initialization the common positive factor is $C=1+31/32$. The implementation uses $L=F/C-1$. Substitution gives $Z/C=1+\sum p_i q_j L_{d(i,j)}$. Every cell then receives an additive log correction of zero at initialization. The code computes the normalizer in at least binary32 outside automatic mixed precision. Floating point errors are assessed separately.

## Scope

Lean checks the product equality, the strict inequality given the two factor products, normalization, the bounds on the original normalizer, centering and the contraction under the stated sign identities. The numerical suite verifies the sign identities for every entry of both axes and the disjointness property over all nonzero row and column differences. It also compares both the values and derivatives of restricted probabilities with an explicit full table. This verifies the calculation at the tested inputs. It leaves the question of useful visual evidence to the reading experiment.

Reproduce the checks from the repository root with a Lean 4.12 mathlib environment and the project's Python environment.

```sh
python research/check_stream_theory.py ThirdCoordinate
python -m pytest -q tests/test_third_coordinate.py tests/test_grid_crossing.py tests/test_grid_crossing_decision.py
```
