# Averaging the evidence of a shared phrase

[Model and protocol](design.md) · [Finite proof](../../../../../research/formal/StreamImpression.lean) · [Proof audit](../../../theory/impression_runs.json) · [Implementation](../../../../../radial/stream_impression.py)

Consider three uncertain cuts, each equally likely to represent A or B. The question contains AA. There are two possible starts of AA in the cuts. The chance of at least one occurrence is $3/8$, from AAA, AAB or BAA. Treating the two positions as independent gives $7/16$. Now ask about AB. No pair of AB occurrences can overlap at distance one. The correct answer is $1/2$, and multiplying miss probabilities still gives $7/16$. Overlap can shift the result in either direction.

The overlap structure of two strings is classical [Guibas & Odlyzko, 1981](https://doi.org/10.1016/0097-3165(81)90005-4). Here both the pattern and its observations consist of physical images. Each position of the input page has its own distribution. The question is fixed. In each of five lengths we estimate two different events before global self-attention.

### Evidence on the page

For a question pattern $w$ of length $k$, let $p_j(v)$ be the chance of the image $v$ at page location $j$. Independent choices give the probability of a particular occurrence as

$$u_i(w)=\prod_{t=0}^{k-1}p_{i+t}(w_t).$$

Different patterns at the *same* start are mutually exclusive. Add $u_i$ once for each distinct length-$k$ question pattern, and place this probability on both the first and last cells of the page window. A question that repeats the pattern gives no additional probability. The implementation builds the window products by doubling length, combining the two halves of each window.

### Evidence in the question

For one fixed pattern let $F_i$ be the event that the earliest occurrence begins at $i$, and write $f_i=P(F_i)$. The events are disjoint. Subtract from $u_i$ all cases where the pattern already occurred earlier. For $j\le i-k$, the event $F_j$ and the candidate at $i$ concern disjoint positions. For $j=i-d$ with $0<d<k$, an occurrence at $j$ forces the first $k-d$ cells at $i$. It can contribute only if $w_d\ldots w_{k-1}=w_0\ldots w_{k-d-1}$. Write $D$ for those compatible shifts. Then

$$
f_i =
u_i\Big(1-\sum_{0\le j\le i-k}f_j\Big)
-\sum_{\substack{d\in D\\d\le i}} f_{i-d}
  \prod_{t=k-d}^{k-1}p_{i+t}(w_t).
$$

To check the factorization, draw two pages independently. Exchange their suffixes immediately after the first pattern. Every factor retains its own absolute location, so the product weight of the ordered pair is unchanged. Whether the first hit is at $j$ depends only on the unexchanged prefix. The unforced end of the later candidate now comes from the second draw. This proves the required independence even when the confidence varies across the page. Lean checks first-hit partition, overlap, the recurrence under the suffix factorization, and the exchange and product identities in the finite setting.

The sum of $f_i$ is the probability we want. Reuse it for all copies of $w$ in the question. Only the most recent $k-1$ possible earlier starts need individual weights. Starts of zero probability can be skipped. The actual implementation works in double precision and passes the measurements to a single-precision network. Its [tests](../../../../../tests/test_stream_impression.py) include exhaustive draws, repeated patterns and a long sequence of fair binary choices. A [second computation](../../../../../research/verify_stream_impression_runs.py) tracks the longest prefix of the pattern at the end of the page read so far.

The expectation identity also holds for each input intensity. It stops at the first nonlinearity. There is no guarantee that running the reader once on these inputs gives the most probable span under all possible sets of visual readings. Real optical errors may be correlated, for example when an entire line is skewed.
