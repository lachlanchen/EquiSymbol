# What the hidden copies predict

A common word in a question may have no relation to the answer. A rare group of strokes in the middle may identify a page. What matters here is the change in the probability of writing the visible question after seeing the page.

Write $x_1,\ldots,x_n$ for a fixed sequence of glyphs in the question. Use the union of training and page alphabets, together with an escape class. All unseen forms outside that union receive the same class. There is no prediction of their exact shape. At each boundary $i$, let $B_i$ be the probability of $x_{i+1}$ under the smoothed history alone. It is strictly positive. For a page of length $m$ write $C_{ik}$ for the number of occurrences of $x_{i+1:i+k}$, including overlapping occurrences. Take $K=8$, $w=1/(32K)$ and $d_i=\min(K,n-i,m)$. The mass of each edge writing the observed run is

$$
p_{ik}=\mathbf 1_{k=1}(1-wd_i)B_i+
  \mathbf 1_{1\le k\le d_i}\,w\,C_{ik}/(m-k+1).
$$

The second term is omitted if the start set is empty. For a fixed eligible length, each start gives exactly one run. Hence summing its conditional masses over possible runs gives one. Summing the weighted lengths together with the ordinary action gives one at every boundary. Length increases strictly and never exceeds the prescribed end. Thus the process terminates and the complete sequence law has mass one. Even with no start on the page there is a background path. For a single replacement of a background run of probability $b$, an address mixture of positive weight helps just when $C_{ik}>(m-k+1)b$. This is a comparison for one run. Applying a rule to each run separately would charge for overlapping matches.

## Summing the paths

All paths reaching $i$ have written the same history. Define $F_n=1$ and $F_i=\sum_k p_{ik}F_{i+k}$. This partitions descriptions of the question by their first endpoint. Let $b_i=\prod_{j=i}^{n-1}B_j$. The desired ratio $Z_i=F_i/b_i$ satisfies

$$
Z_n=1,\qquad Z_i=\sum_k (p_{ik} b_{i+k}/b_i) Z_{i+k}.
$$

Each term divides by the background probability of the entire intervening run. The programme uses base-two logarithms and addition of likelihoods in the log domain. For a page with image rank $r$, the combined score is $\log_2 Z_0-2\log_2 r$. Rank is one plus the number of strictly larger image scores in this volume. A tie in the combined scores goes to the earlier page. Using the same question twice prevents interpreting the result as the posterior under an independent page prior.

Conditioned on reaching boundary $i$, the posterior mass of the observed jump of length $k$ is its summand divided by $Z_i$. This sums to one. Multiplying by the chance of visiting $i$ gives a marginal. We record the most probable copy event at each boundary on the leading page. Its first matching offset is a witness. The marginal is for all its addresses together. It is neither a unique alignment nor evidence of a correct answer.

One can replace each suffix ratio with an upper bound $U_i$. If $U_n\ge1$ and $U_i\ge\sum_k(p_{ik}b_{i+k}/b_i)U_{i+k}$ everywhere, backwards induction gives $U_i\ge Z_i$. When $U_0<r^2 Z_0^{\rm first}$, the page cannot beat or tie the image winner. The reported experiment evaluates every page. It does not rely on rounding bounds for pruning.

[Lean](../../../research/formal/QuestionLikelihood.lean) counts **remaining** letters, so its index $0$ is this calculation's endpoint $n$. It verifies uniqueness, the change of measure, the conditional sum, the comparison bound, the mixture identity and the single-run test. The proof concerns real arithmetic and finite sums. Rendering, count construction, the interpretation of glyphs, and floating point behaviour need separate checks.
