# A sharp stopping rule for visual search

[Protocol](protocol.md) · [Lean 4.12](../../../research/formal/VisualCompetition.lean) · [Axioms](proof.json)

A picture can have 96 proposals. A conditional location map and the word the reader has already written give a weight $p_i>0$ to each one. How many of them must a second recogniser see before its choice is certain?

## One rule for incomparable scores

Use unnormalised mass, total $T$. Imagine four independent draws with replacement with probabilities $p_i/T$. Take the first draw attaining the highest recognition score in the sample. The distribution of the selected draw is an instance of [best-of-n sampling](https://arxiv.org/abs/2401.01879). We compute its **mode** without drawing anything. There are no additional samples from the language model.

Write $a$ and $b$ for the total weights of sites scoring strictly below and at or below $i$, respectively. The winning draw can occur first, second, third or fourth. All preceding scores must be strictly smaller and all following scores can be equal. The numerator of the resulting probability is

$$
M_i(a,b) = p_i (b^3+ab^2+a^2b+a^3)
         = p_i(a+b)(a^2+b^2).
$$

The common denominator is $T^4$. A tie class contributes exactly $b^4-a^4$, so the law sums to one. Equal scores reproduce the prior. Any strictly increasing change of scale leaves the law unchanged. Four is a fixed experimental choice of how strongly to favour a better score. The result does not imply that four is optimal.

## Deciding from partial information

The read sites now have known scores. Compute $a_i,b_i$ within that set only. The total unread weight is $R$. Write $m_i(x)=M_i(a_i+x,b_i+x)$. Consider the claim that a read site $w$ is the unique mode for **every completion of the unread scores by real numbers**. The following strict tests, one per opponent, are jointly necessary and sufficient.

| Opponent $j$ | Test | A least favourable placement of the unread sites |
| --- | --- | --- |
| Lower score than $w$ | $m_w(R)>m_j(R)$ | All below both |
| Equal score | $p_w>p_j$ | Any |
| Higher score than $w$ | $m_w(0)>m_j(R)$ | All strictly between the two |
| Unread | $m_w(0)>T^4-(T-p_j)^4$ | All above the read sites, $j$ alone highest |

The last three rows follow by monotonicity or cancellation. For the first row take a separating threshold $B=b_j\le a_w$. Let $x\le R$ be the unseen mass at or below $j$. Increasing the smaller endpoint shift at $j$ to $x$, and decreasing both shifts at $w$ to $x$, can only make the contest harder for $w$. For every $z\le B$,

$$
(z+x)(B+R)\le(z+R)(B+x).
$$

The inequality reverses for every $z\ge B$. Multiply it into the three factors in each monomial of the mass. Increasing the common shift from $x$ to $R$ favours the lower-scoring rival in relative terms. Checking $R$ is sufficient, and this placement is feasible. Ties with an unread site are included in these bounds. Different rivals can attain their worst cases under different completions. One simultaneous worst completion for every rival is unnecessary.

The Lean theorem **Bank.certificate** treats the read and unread sites as arbitrary finite types with positive weights. It takes the score of every read site as fixed and quantifies over all functions from unread sites to the reals. **Bank.high_exact**, **Bank.low_exact** and **Bank.unread_exact** include necessity as well as sufficiency. Any site without a strict guarantee at exhaustion is resolved by the usual first maximum. A strict certificate concerns a ranking rule, never the truth of the proposed answer.

## Search

Before scoring any sites, a site of mass $p$ faces its worst challenger when it ranks uniquely last and that challenger of mass $q$ ranks uniquely first. Thus test $p^4>T^4-(T-q)^4$ using the two largest weights. If that fails, query in descending prior order. After reading the first block an unread site cannot be a guaranteed strict winner. Its mass is at most that of the first site and it could be ranked last with the first ranked highest. The only possible read winner is the unique maximiser of $m_i(0)$, because placing every unread site higher is admissible. Check this candidate against the table. It suffices to use the heaviest unread site in the final row.

Take blocks of eight, processing a short last block in full. The prior starts with binary64 exponentials of the archived scores after subtraction of the largest. Represent each positive weight as an integer with a common power-of-two denominator. Cancel this denominator from all comparisons. Sum, multiply and compare Python integers exactly. The neural score itself is a finite-precision measurement. Changing a batch shape may change it. The full execution with identical block shapes separates that issue from correctness at fixed scores.

## Measurement

The full bank control calls the causal recogniser once on all crops of a picture for a given query. The grouped control and stopping procedure submit the same ordered crops in blocks of eight. They encode the original RGB crops anew. A second greedy pass produces the edit comparison. The proposed strings come from the frozen reader alone. Prefix likelihoods reuse the encoder state for each distinct legal case variation and sum natural log probabilities including the end action. Requests without a legal variant need no external score. A score which is constant on all proposals leaves the map unchanged.

Measure from the decoded input picture and two sets of prior energies through crop selection, synchronising CUDA before and after. Time the full and stopped paths separately and alternate their measurement order by request. Return the original pixels of the selected region as a separate step. Compute time per request with 10,000 paired resamples of source photographs and the original seed. Report execution against the conventional full recogniser even if the grouped time is less favourable. The cost of the writer, first map, crop detector and first comparison remains in [the preceding experiment](../glyph-reentry/).
