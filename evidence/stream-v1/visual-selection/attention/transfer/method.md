# When does the visual reader recover the same location?

Suppose a frozen language head looks most strongly at the third drawing in a passage. Can a reader trained from its attention scores reproduce that location from pictures alone? The [training objective](design.md) measures a discrepancy over the whole passage. A small average discrepancy can hide a reversal between the two strongest positions. The gap between them matters.

## A check per head

Let $p$ be the distribution obtained by raising two to the power $-b/6$ for each recorded byte $b$ and dividing by the sum over the article. Let $q$ be the model's softmax on those same positions. Both distributions have strictly positive entries. The [training projection](../../../../../research/stream_attention_transfer.py) computes the logits of $q$ from visual states. It is discarded after training.

If $i$ is the unique maximizer and $r$ is the second-largest mass of $p$, then

$$
2D_{\rm KL}(p\Vert q)<(\sqrt{p_i}-\sqrt r)^2
\quad\Longrightarrow\quad q_i>q_j\ \text{for every }j\ne i.
$$

The logarithm is natural. To see why this works, apply $\log u\le u-1$ to $\sqrt{q_k/p_k}$ and sum after multiplying by $2p_k$. This gives $\sum_k(\sqrt{p_k}-\sqrt{q_k})^2\le D_{\rm KL}(p\Vert q)$. If $q_j\ge q_i$, the difference in square roots at $i,j$ in the teacher is at most the sum of the two absolute errors. Squaring yields the contradiction. A strict inequality excludes ties.

The [Lean proof](../../../../../research/formal/StreamAttentionTransfer.lean) proves both the pairwise and the unique-maximum versions on any finite index type. The [kernel audit](../../../theory/stream-attention-transfer.json) records the five declarations and their axioms. The [training check](../../../../../research/train_stream_attention_transfer.py) recomputes each distribution in binary64 on the first sixteen training requests, compares the mean loss to the training implementation and requires a further $10^{-12}$ gap before counting a certificate. This numerical check allows roundoff and does not formally enclose every floating-point operation.

This result concerns the recorded conditional attention distribution. It makes no assumption that its peak points to the correct answer. Neither agreement on training examples nor recovery of a single position guarantees that the reader will correctly select both boundaries of a new passage. Those outcomes require direct tests.
