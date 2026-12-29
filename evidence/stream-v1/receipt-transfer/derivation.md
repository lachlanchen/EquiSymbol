# Expanding a pen and learning a range of possible locations

Two different ambiguities arise when adapting to a new alphabet. A new mark needs its own score. Repeated copies of a number on the same page may legitimately have the same label. The [eight results](../../../research/formal/ReceiptTransfer.lean) concern the initialization and the training law. [Kernel check](kernel.json) · [scoring model](../../../equisymbol/visual_dialogue/receipt_transfer.py) · [partial loss](../../../research/receipt_transfer/partial.py)

## Retaining the relative preferences of the pen

For $n+1$ events, let $a=1/\sqrt{n+1}$ and $b=a^2/(1-a)$. Use $n$ real coordinates with columns $e_i-b\mathbf 1$ for the first $n$ events and $a\mathbf 1$ for the last. This is the retained block of a Householder transformation. Its Gram matrix is $I-\mathbf 1\mathbf 1^\top/(n+1)$. In particular the squared distance between any two distinct columns is two. Encoding scores $z$ by this matrix and reading them out by its transpose subtracts one common offset from every score.

Let $C$ and $D$ be the old and enlarged codes. To expand the final affine layer, use the enlarged code on the concatenated logit vector $(C^\top(Wx+b_0),-6,-6,-6,-6)$. This is still an affine map. Reading back with $D^\top$ gives precisely the old pairwise log odds in exact arithmetic. This includes the blank event. Conditional on drawing one of the old events, its probability is unchanged. The extra events consume mass, and the absolute probabilities, alignment sums and later trained decisions can change. The theorem does not establish reduced network parameters or accuracy. The implementation uses floating point and measures discrepancies in the preflight.

## A repeated number is ambiguous evidence

Take a set of compatible sites $S$, with logits $z_i$ and softmax probabilities $p_i$. An observed field costs $-\log\sum_{i\in S}p_i$. Differentiate in one coordinate, holding the sums of the other positive weights fixed.

$$
\partial_i L=p_i-\mathbf1_{i\in S}\frac{p_i}{\sum_{j\in S}p_j}.
$$

For two compatible sites and any positive incompatible mass, the derivative on the second site is negative. If the first site alone is declared correct it is positive. The two annotations thus ask for **opposite updates**. Moving weight between compatible sites while preserving its sum leaves the cost invariant. A more accurate total alone cannot certify which printed occurrence provided the evidence. The application retains the actual chosen crop. A missing supervision set contributes zero under the partial rule and is kept separate from a label asserting the field is absent.
