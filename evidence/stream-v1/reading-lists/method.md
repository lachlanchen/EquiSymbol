# Computing an answer size from the image

This note fixes the numerical method for the [registered comparison](protocol.md) before reading the evaluation pages again. The algorithm groups marks without consulting their character names or language. Rates come from the original, fixed Pooled visual reader.

## Grouping and ordering

Give equal glyphs equal temporary integer IDs, then sort the suffixes of the pictured page by their first 96 IDs, padding short suffixes with a distinct sentinel. At each length all equal prefixes are consecutive. Add the positive rates of each run with a compensated sum, retain a largest-rate position as a witness, and prefer the earlier position if tied. Ordering equal rates by witness and then by length makes the returned set reproducible. This gives the same groups as comparing every pair of blocks pixel by pixel, without a collision assumption on substring hashes. Here equality means equality of the original reader's visual keys.

Let $B_i$ be independent Bernoulli indicators, $r_i$ the summed rate, $p_i=1-e^{-r_i}$, $N=\sum B_i$, $\mu=\sum p_i$. Order by decreasing rate. For any fixed positive prediction size $k$, the best choice is a prefix. Conditioning on all indicators other than two alternatives $i,j$ gives an expected advantage for choosing $i$ of $2(p_i-p_j)/(k+1+N_{-ij})$. This is the independent-label result used in [the registration](protocol.md). Sorting by membership probability need not be valid under arbitrary dependence.

## Where to stop

Write $S_k=\sum_{i\le k}p_i$ and $U_k$ for the expected part F1 of the prefix. Then

$$
U_0=e^{-\sum_i r_i},\qquad
\frac{2S_k}{k+1+\mu}\le U_k
=\sum_{i\le k}2p_i\,E\left[\frac1{k+1+N_{-i}}\right]
\le \frac{2S_k}{k}.
$$

The lower bound follows by convexity after conditioning on $B_i=1$. The upper bound is nonincreasing in $k$ because it is twice a prefix average. A lower bound obtained at any nonempty size is enough to prune large sizes for *all* four policies, including Required. Keep at least the complete Mode size so that its expected F1 can be reported too. Stop before an upper bound below the incumbent lower bound, allowing $10^{-12}$ absolute slack. Reject an unproved search past 4,096 outputs. The empty action has separate utility even when every individual probability is small.

## A positive integral

For $x\in[0,1]$, write $g_i=1-(1-x)p_i$ and $G=\prod_i g_i$. The identity $1/(k+1+n)=\int_0^1 x^{k+n}\,dx$ gives

$$U_k=2\int_0^1 x^k G(x)\sum_{i\le k}\frac{p_i}{g_i(x)}\,dx.$$

Evaluate only at interior nodes. Use shifted Gauss–Legendre quadrature with positive weights summing to one. With $K$ retained positive sizes use order $q$ satisfying $2q\ge K+(e-1)\mu+46$, at most 4,096. The rule integrates every polynomial up to degree $2q-1$. Each term after cancellation is a nonnegative combination of monomials $x^{k+N_{-i}}$. For higher degrees the quadrature and integral both lie in $[0,1]$. By the exponential Markov bound and $\prod_j (1+(e-1)p_j)\le\exp((e-1)\mu)$, the absolute error at any retained size is at most

$$2\mu\exp((e-1)\mu +K-2q)\le 2\mu e^{-46}.$$

For $p_i\le 1/8$, accumulate their contribution to $\log G$ using the first 16 power sums of $p_i$. The omitted negative tail in $\log G$ has magnitude at most $\mu(1/8)^{16}/[17(1-1/8)]$, uniformly in $x$. Use direct logarithms for the larger probabilities. This is a real-arithmetic bound on the truncations. It does not certify binary64 library functions, close ties or statistical calibration. Keep the smallest size if computed utilities coincide. Score any resource failure as a miss.

## Independent check

Enumerate all outcomes on small cases. On real cases reconstruct visual equivalence with a second grouping method, compare the old inspection columns, totals and packet identities, and check utilities by a different quadrature order with an independent product calculation. Recompute the winning size, each action, original coordinates and requested image crops. Publish discrepancies, including ties, before recommending this decision for use. Unreadable output occupies a slot. The utility is a prediction for exact visible identities from the model, whereas observed F1 allows the same normalization and best-reference comparison as the preceding study. A discrepancy measures both calibration and differences in the object scored.
