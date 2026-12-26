# What can be bounded after another round of teaching?

Each block shares one [learned rotation](../reading-rotation/theory.md) at two normalization sites. Store a fixed anchor $M_0$ even when a run starts at a later checkpoint. Renormalizing its first axis can leave a rotation unchanged. A bound on displacement in parameter space would charge for that change and miss the effect of division by a small norm. We instead restrict the change of the actual linear map.

## Four directions

Write each rotation as $I + LR$, with two columns in $L$ and two rows in $R$. In this section $M_0$ and $M$ denote the two full maps and $L_0,R_0'$ the two factors of the anchor. Then

$$
M-M_0=A B,\qquad A=[L,L_0], \quad B=[R;-R_0'].
$$

With width 4,096, a dense difference would have 16,777,216 entries per block. The [implementation](../../../equisymbol/learn_pages.py) uses the inner product of two four-by-four matrices. The equality follows by expanding the squared entry in row $i$, column $j$ into a pair of sums over $k,t$ and exchanging finite sums.

$$
\|M-M_0\|_F^2
=\sum_{k,t}\left(\sum_i A_{ik}A_{it}\right)
                 \left(\sum_j B_{kj}B_{tj}\right)
=\langle A^\top A, B B^\top\rangle_F .
$$

For any row $x$, Cauchy–Schwarz in each output column gives

$$
\|x M - x M_0\|_2^2\leq \|x\|_2^2 \|M-M_0\|_F^2 .
$$

The sum of actual squared movements over the standard basis is exactly the measured squared distance. A rank-one change can attain the upper bound for a single unit vector. These statements hold for arbitrary factors, including dependent columns.

## What the reader enforces

After each Adam proposal we evaluate the two Gram matrices in binary64 from the stored coordinates. Any block exceeding radius 0.35 moves towards the initial anchor in parameter space. We remeasure the resulting map. We do not need monotonicity along the segment or claim to find a closest feasible point. We reject a step if it cannot meet the bound. The estimate therefore controls a common input at one site even after a series of saved and restored runs. Two different full runs can reach that site with different inputs.

The [Lean file](../../../research/formal/LocalLessons.lean) proves the cancellations, Gram identity, uniform estimate and coordinate-probe equality over the reals. Its [kernel output](proof.json) records the dependencies. Numerical tests compare explicit rectangular maps against the thin products. Floating-point rounding of factors and the subsequent bfloat16 activation are outside the exact identities. There is no bound here on the number of changed answers or on generalization.
