# Two distances for 34,840 character addresses

[Reader trial](method.md) · [Lean source](../../../research/formal/StreamFourLines.lean) · [Kernel check](../theory/four-lines.json) · [Implementation](../../../radial/stream_reading_layer.py) · [Tests](../../../tests/test_stream_reading_layer.py)

Two identical columns of pixels can still have different meanings. No choice of code can recover information lost in print. A code can control the cost of using neighbouring evidence to choose among the surviving readings.

For an address $193a+b$, combine four coordinate vectors, each with a single nonzero entry,

$$u(a,b)=(e_a,e_b,e_{a+b},e_{a+2b}).$$

All four subscripts use arithmetic modulo 193. Two different addresses agree in at most one coordinate. For instance, the last two subscripts determine $b$ by subtraction, then $a$. The first and last determine $2b$, and $97\cdot2=1$ in the field. The [kernel check](../theory/four-lines.json) covers all six pairs. This property permits recovery from any two **correct** blocks. It does not protect a decoder from two faulty blocks.

A disagreement costs two squared units, giving distances squared of 6 or 8. Both occur in the deployed address set. Relative to address zero, $(1,0)$ agrees in one block and $(1,1)$ in none. Dividing $u$ by two gives unit length and squared distances 1.5 and 2. There is no exact equidistance claim. In a single shared alphabet, a nondegenerate regular simplex of 34,840 points would require at least 34,839 dimensions.

## Learning with shared coordinates

Let $h$ be the contextual vector with an appended constant. Each coordinate table has 193 rows $W_{kj}$. Write $A_k(i)$ for address $i$ in table $k$. In the second term, $q$ and $r_i$ are fixed features of the observed strokes and a reference shape. Use a single softmax over the legal labels with scores

$$s_i=\tfrac12\sum_{k=1}^{4}W_{k,A_k(i)}h+48\,q^\top r_i.$$

The four rows can be combined once per class before the large matrix product. In reverse, each table row receives half the sum of gradients at its assigned addresses. This handles unequal numbers of legal labels per row. Multiplying independently normalized block probabilities and ignoring missing addresses would in general give the wrong total mass. The Lean identities cover the exact sum and its adjoint. The floating-point and gradient checks are separate tests.

With a 192-dimensional contextual vector and bias, the trainable readout costs 148,996 scalars versus 6,724,120. The complete contextual layer has 1,371,076 versus 7,946,200 trainable scalars for inference. Sharing also imposes a restriction. For a fixed $h$, the learned part belongs to the span of 772 columns, with at least three dependencies since each block sums to the all-ones vector. The learned corrections cannot be arbitrary independent class scores. The camera, reference matrix, character inventory and language model must be accounted for separately. This figure alone says nothing about reading accuracy, speed or savings across the full system.
