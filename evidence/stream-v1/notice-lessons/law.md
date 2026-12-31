# Where can a quotation end?

[Model](../../../equisymbol/long_quotes.py) · [Real-number proof](../../../research/formal/LongQuotes.lean) · [Kernel record](kernel.json) · [Dense comparison](../../../tests/test_long_quotes.py) · [Replay](../../../docs/reading-mathematics.md#check-the-statements)

A page of 4,096 marks has 8,390,656 nonempty continuous quotations. The earlier phrase scorer considers only the 388,656 that are at most 96 marks long. A learned endpoint can come from a different window than the one that supplied the start. We retain the identified marks and assign each to just one window before scoring. This avoids counting an interval several times simply because one of its endpoints lies in an overlap.

## Two prefix computations

Number observed marks from zero. Let $i$ and $j$ be the first and **last** included marks. Return the half-open strip $[i,j+1)$. For widths through $w=96$ the existing local interaction depends jointly on both endpoints and a length bias. For $j\ge i+w$ put $k=j-w$. The remaining 8,002,000 intervals on the full page have a one-to-one indexing $0\le i\le k<n-w$. Each has a score

$$
T(i,k)=s_i+g_i+e_{w+k}-\sum_{t=i}^{k-1}r_{w+t}.
$$

Here $s$ and $e$ are the start and end scores. The new head supplies a continuation preference $g_i$ and a nonnegative rate $r_t$. The rate sum is empty for width 97. Increasing the distance can still improve the score because the observed endpoint changes.

Set $P_k=\sum_{t<k} r_{w+t}$, $a_i=s_i+g_i+P_i$ and $b_k=e_{w+k}-P_k$. Then $T(i,k)=a_i+b_k$. Sum and maximum follow from

$$
Z_{\rm wide}=\sum_{k<n-w}\exp(b_k)\sum_{i\le k}\exp(a_i),\qquad
M_{\rm wide}=\max_{k<n-w}\left(b_k+\max_{i\le k}a_i\right).
$$

For $n\le w$ omit this branch. Use the log of the sum of local and wide masses as the single normalizer. A label can credit several physical occurrences. Its negative log likelihood subtracts the log of their summed weight from the log normalizer. At inference each individual location competes. Equal maxima prefer the local branch. Ties within the local branch follow its flat order. In the wide branch take the earliest winning end and then the earliest winning start.

The two accumulators add linear work in $n$ beyond the $O(nw)$ local band. No wide rectangle is materialized. These bounds apply to the selector. The camera, overlapping window encoder, posterior readout and output transfer have separate costs.

## What the factorization forbids

Suppose two starts are legal for a given wide ending. The later ending adds the same amount to both scores. A strict preference between them can never reverse just because we move the end further down the same observed page. A user might need the beginning of a different sentence when the quotation ends in a different paragraph. The wide model can use the whole available context at each endpoint, yet it cannot express that reversal with fixed endpoint features. This restriction buys the two prefix computations. Within the local band the endpoint interaction has no such restriction.

The ten Lean statements establish the interval indexing, endpoint decomposition, prefix recurrence, equality with enumeration, empty range, start order, maximizing witness, normalization order, charge bound and the obstruction to a reversal. They concern exact real arithmetic for fixed inputs. The numerical tests compare the actual layer with enumeration, differentiate accepted intervals, check padded rows and include a full 4,096-mark page. They cannot certify all floating-point ties or the reader's accuracy.
