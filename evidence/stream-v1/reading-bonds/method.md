# Which positions belong together?

Think of the two digits in a time on a printed notice. Their chances of belonging in the answer tell us little about whether to return them together. The answer to that second question can change the best quote even with **identical probabilities for every individual mark**.

The [visual reader](../../../equisymbol/document_eye/connected.py) sees the question and the positions on a page. Its output distribution has one binary variable per position, one parameter per edge and no restriction on the number of regions. The input order is that of the camera. Losing a character at detection is still possible.

### A distribution with a fixed marginal at each location

Let $p,q$ be the probabilities at two consecutive locations. For an edge value $r$ set

$$
j=(1-r)pq+r\min(p,q),\qquad
J=\begin{pmatrix}1-p-q+j&q-j\\p-j&j\end{pmatrix}.
$$

The rows sum to $1-p,p$ and the columns to $1-q,q$. Divide each row by its sum. Start with the predicted probability at the first site. Applying these transitions recovers the predicted marginals at all sites. Each joint table is feasible, and increasing $r$ increases the probability of selecting both sites. The choice $r=0$ gives independent decisions. This family can express positive dependence. An edge with negative association is outside it.

For training, compute all the observed entries in parallel. If the desired previous and current events have marginal probabilities $a,b$, the probability of the second given the first is $(1-r)b+rd/a$. Here $d=\min(a,b)$ if both answers agree, and $d=\max(0,a+b-1)$ otherwise. The loss includes the first site even on a page containing no selected marks. All probabilities used by this term lie strictly inside the unit interval.

### Optimizing the expected F1 of the positions

For a proposed set $A$ of size $k>0$ and random true set $Y$, write $M=|Y|$. The decision maximizes a sum of $k$ individual values, each depending on that *same proposed size*.

$$
\mathbb{E}\left[\frac{2|A\cap Y|}{k+M}\right]
  =\sum_{i\in A} 2\int_0^1 t^k H_i(t)\,dt,\qquad
H_i(t)=\sum_{Y\ni i}P(Y)t^{|Y|-1}.
$$

Compute all the $H_i$ by a forward and a backward pass. Multiply the path weight by $t$ whenever a selected mark is traversed, omitting that multiplier at the current mark. The prefix includes the probability of selecting it. The suffix starts conditional on selection. Their product is exactly $H_i(t)$. This construction includes paths with a single selected position. The empty path earns zero for every permitted quote.

The [CPU implementation](../../../equisymbol/document_eye/bonds.cpp) carries 42 positive quadrature nodes at once. It evaluates the three-point Gauss rule on the intervals with endpoints $0,1-2^{-1},\ldots,1-2^{-13},1$. For every integer $s$ from 1 through 16,384 the [coefficient check](quadrature.json) bounds

$$
\left|s\sum_j w_j t_j^{s-1}-1\right|<0.000062.
$$

The [checker](../../../research/reading_bonds/quadrature.py) represents the stored nodes and weights as integers divided by $2^{112}$. At every multiplication it rounds the lower endpoint down and the upper endpoint up. It checks all denominators with integer inequalities. The largest bound was 0.000060382 at 16,384. Since the overlap coefficients are nonnegative, the same relative bound holds for every candidate's expected score. Thus in real arithmetic the chosen response attains at least **499969/500031** of the optimum under this law.

### Searching over lengths

The approximate gain for one mark has the form $f_i(k)=\sum_j c_{ij}t_j^k$ with $c_{ij}\ge0$. A chord bounds every such gain from above. At lengths $a<k<b$ let $U_a(k)$ be the sum of the **largest k** gains at length $a$. Compute $U_b(k)$ the same way. No set of size $k$ can score more than

$$
\frac{b-k}{b-a}U_a(k)+\frac{k-a}{b-a}U_b(k).
$$

Interpolating the best *answers* at lengths $a$ and $b$ could discard the winner. A check needs the two complete sorted prefix arrays. The [selector](../../../equisymbol/document_eye/bonds.py) tests an interval's endpoints and bisects only where the chord cannot exclude a winner. The working implementation also retains a numerical guard of $10^{-10}$ before pruning. A case with many ties can require all lengths.

### Scope

The [21 Lean results](../../../research/formal/ReadingBonds.lean) cover feasibility and transport of the marginals, the path sum, the marked prefix and suffix, the fixed-size ranking, the chord bound including changes of rank, and the transfer of coefficient error to the optimized value. The [kernel record](kernel.json) identifies the checker and axioms. The proof of the final fraction assumes the coefficient bound and exact arithmetic. The finite check of the coefficients and the comparisons against [enumerated paths](../../../tests/test_reading_bonds.py) and [direct training calculations](../../../tests/test_connected_reader.py) are executable evidence. Neither establishes calibration of the learned law or correctness of a particular answer. An application user receives the original glyph images. Reading and verifying them remains necessary.
