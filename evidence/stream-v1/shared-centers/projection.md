# Which lexical updates can sharing represent?

The [seven Lean results](../../../research/formal/SharedCenters.lean) and [their verification](kernel.json) concern the following geometry. Consider one coordinate of one block. Suppose $n$ words use the same address and the update each would take separately is $g_i$. Every represented update has one common value. Let $m=\sum_i g_i/n$. For any proposed move $v$,

$$
\sum_i(g_i-v)^2=\sum_i(g_i-m)^2+n(m-v)^2.
$$

The mean is optimal. The part of the squared movement that can be represented is $nm^2$. If $k$ of the $n$ words have a nonzero request, this is at most $k/n$ of the total requested squared movement. A uniform move on $k$ words, zero elsewhere, attains this bound. Two opposite requests can cancel completely. Splitting a class of size $n$ into two groups of sizes $a$ and $b$ reduces the least squared error by

$$
\frac{ab}{a+b}(m_a-m_b)^2 .
$$

These identities add across coordinates. In particular, an unvisited word is part of the calculation. Changing a prototype also moves the unvisited words assigned to that prototype. The usual chain rule accumulates a **sum** of derivatives into each prototype. The optimal approximation to a table of separate derivative vectors uses the **mean**. The optimizer, step length and curvature determine how such changes affect a real reader.

## Check on the fitted task

Before fitting the matched models, fix a diagnostic on the [shared model](protocol.md) only. Use its archived initial and final tensors on the first 16 complete training batches in stored order. Turn dropout off and use the same log loss and same-page term as training. Compute the unscaled derivative at the input to the transformer by retaining gradients on the expanded vocabulary output. Sum repeated uses per vocabulary row. Measure the fraction of squared derivative energy shared addresses could retain and the upper bound from the number of distinct visited rows per address. Include every ordinary row, ignoring the five special entries which have independent vectors. Check the aggregated gradient against the actual prototype gradient, and check the projection residual and split identities separately in double precision. Use the lower and upper halves of the ordinary row indices for this last check. No update, new fit or evaluation label enters this measurement. The bound concerns representable movement in embedding space. It cannot predict a change in question accuracy.
