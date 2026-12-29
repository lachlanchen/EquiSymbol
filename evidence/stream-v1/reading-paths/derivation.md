# How much does a run of visible marks tell us?

A common stroke can be easy to find and carry very little evidence. A rare shared shape can help even if neither optical reader puts that shape first.

## From two observations to one factor

Suppose the two observations have likelihoods \(f_c,g_c\) given mark \(c\). Under a shared mark assume conditional independence. Under unrelated marks assume independent choices from the same positive prior \(\pi\). With \(a=\sum_c \pi_cf_c\), \(b=\sum_c \pi_cg_c\) and corresponding optical posteriors \(p,q\), the likelihood ratio is

\[
B=\frac{\sum_c\pi_cf_cg_c}{ab}
 =\sum_c\frac{p_c q_c}{\pi_c}.
\]

An uninformative observation \(p=\pi\) gives one for every normalized \(q\). In the implementation a site has five quantized weights, the background has one pseudocount per direction, and neighboring crops can overlap. This motivates a similarity measure. The derivation does not establish that the observed weights are calibrated posteriors.

## Unknown start, end and alignment

Every pair of positions may begin a run. Each continuation costs a factor \(3/4\). On each side independently, a gap spans one step with probability \(3/4\), two with probability \(1/4\). Multiplication gives the four continuation weights \(27,9,9,3\) in units of \(1/64\). Let \(u\) be a table of weights for paths with exactly \(k\) gaps. Its successor at \((i,j)\) is the local \(B_{ij}\) times the weighted sum of the four predecessor values. Adding a fresh start yields the single recurrence

\[
F_{ij}=B_{ij}\left[1+
\frac{27F_{i-1,j-1}+9F_{i-1,j-2}+9F_{i-2,j-1}+3F_{i-2,j-2}}{64}\right].
\]

Outside either page the value is zero. Every step consumes at least one query position, so \(n\) gaps exhaust a length-\(n\) query. Where there is no shared direction, \(B_{ij}=0\) and the entire term vanishes. The [scoring loop](../../../equisymbol/document_eye/paths.cpp) only visits matches, retaining the current and two preceding rows. A missing site has no value, but a two-step jump can cross it. A page change invalidates previous rows.

## A length correction with no fitted parameter

Set every \(B_{ij}\) to one. The contribution for exactly \(k\) gaps factors into the continuation cost and the two probabilities of fitting the run up to each endpoint. Summing over endpoints of a side of length \(n\) gives its expected number of possible placements. If \(R_k\) counts skipped positions in \(k\) independent gaps,

\[
A(k,n)=\mathbb E[(n-k-R_k)_+],\qquad
Z(n,m)=\sum_{k=0}^{n-1}(3/4)^k A(k,n)A(k,m).
\]

When \(n\ge 2k\), clipping is inactive and \(A(k,n)=n-5k/4\). Only the shorter boundaries need the distribution of \(R_k\). The score is \(\log_2(\sum_{ij}F_{ij}/Z)\). The denominator is positive for nonempty inputs. A uniform field of unit evidence then scores zero whatever the lengths. Zero summed evidence gives negative infinity.

[Seventeen Lean results](../../../research/formal/OpticalRuns.lean) cover the local identity, recurrence, boundary, factorization, positivity and affine interior. The [audit](kernel.json) records the checked declarations. These statements use real arithmetic. The numerical tests compare the actual sparse code with explicit path sums, boundary fixtures and a separate [reverse traversal](../../../research/reading_paths/reverse.cpp). Quality and speed require their own measurements.
