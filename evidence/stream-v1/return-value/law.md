# How much must a change of question move the answer distribution?

[Six results in Lean](../../../research/formal/ReturnValue.lean) · [Kernel check](kernel.json) · [Training and test](protocol.md)

Suppose the same page is shown twice. Both questions have an answer, but no numerical reply is correct for both. Let $A$ and $B$ collect all answers acceptable on the first and second questions. Include all routes to a value, whether they select it directly, quote a span or calculate it from other values.

Put $p=P_1(A)$, $q=P_2(B)$ and $r=P_2(A)$, where $P_i$ is the output law on question $i$. Since $r+q\le 1$, an upper bound $d$ on $p-r$ gives

$$p+q\le 1+d,\qquad pq\le ((1+d)/2)^2.$$

The first inequality follows by adding the two bounds. For the second, use $(p-q)^2\ge 0$. The product is the success probability for two **independent draws**. With positive probabilities the sum of the two negative log likelihoods is at least $2\log(2/(1+d))$ in nats. A common distribution thus costs at least two bits on the pair, or one bit per question. It earns at most one quarter both correct under sampling. For any $d$ between zero and one the two distributions $((1+d)/2,(1-d)/2)$ and its reversal attain the product bound. The credit bound also holds with $d$ equal to total variation, since that bounds movement on every event.

The application chooses one reply deterministically. An identical prediction cannot equal two distinct numbers. This last statement applies to a fixed decision rule that ignores the changed question. The sampling bound cannot be used as a bound on the success rate of a deterministic decoder whose preferred answer can switch at a near tie.

## From a value to one observed location

For a uniquely mentioned training numeral, let $j$ be its address. The probability assigned to answering by directly reading this location is the product of the positive-answer probability, the conditional probability of reading and the conditional probability of $j$ within that branch. [The loss](../../../research/return_value/learning.py) uses the negative log of this product plus the earlier script term. Summing all matching routes can only increase the probability of the requested value. The [calculation proof](../../../research/formal/ReadingQuantities.lean) gives this event refinement for finite scores. We check both losses and the normalization before training.

The training intervention supplies different requests for the same ink. Neither the inequalities nor a high training score says whether the network learns to distinguish them on a different source. This is why the evaluation counts mixed pairs and records the actions supporting each returned value.
