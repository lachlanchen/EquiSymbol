# Reading a word in two places

Two marks that look like different letters at a single instant can still belong to the same word. A query and a printed heading may take different numbers of frames. Here the model sums the probability of agreement across both readings, including repeats and blanks on both sides.

Each word distribution uses [connectionist temporal classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf). The comparison is a specialization of [rational kernels](https://www.jmlr.org/papers/v5/cortes04a.html). As in [weighted transducer composition](https://cs.nyu.edu/~mohri/pub/ecai.pdf), counting the same pair of paths twice through different orders of silent steps would change the result. The calculation below exploits the two CTC collapse rules to carry just the preceding labels and a fixed order for silent steps.

Let \(p_i(c)\) and \(q_j(c)\) be row-normalized probabilities, with blank \(0\). A frame emits its symbol when it is nonblank and differs from the preceding frame. Each tape starts at blank. This is the [CTC convention](https://www.cs.toronto.edu/~graves/icml_2006.pdf). Let \(P(w), Q(w)\) be the resulting laws on strings. The nonempty match score and normalized affinity are

\[
 K(P,Q)=\sum_{w\ne\varnothing}P(w)Q(w),\qquad
 C(P,Q)=\frac{K(P,Q)}{\sqrt{K(P,P)K(Q,Q)}}.
\]

Empty responses contribute zero. A zero norm has no evidence of agreement. For positive norms the score lies in \([0,1]\) by the squared distance between normalized laws. This is a similarity. A calibrated probability of matching meanings would require a different argument.

## Why not compare only the most likely paths?

With one letter and three frames, give the letter probabilities .58, .49 and .58. The most likely path writes two letters. Only that path writes two, with probability .171564. Blanks throughout have probability .089964. A single letter has probability .738472. Comparing to two certain readings, one of each length, reverses the choice. None of these probabilities is a measured accuracy.

## Summing each path pair once

If two collapsed words agree, the first emitting frame on the left must meet the first emitting frame on the right, and so on. There is no need to choose an alignment between the intervening silent frames. Take all left silent moves first, then all right silent moves, then one joint emission. The same rule consumes a final silent tail. Permitting arbitrary shuffles would count some frame pairs more than once.

After emitting \(c\), a silent frame may repeat it or pass to blank. After passing to blank, only blank is silent. Track the last common symbol and one bit on each side. Denote repeat by \(r\), release to blank by \(b\). Use \(H\) before swallowing the right silent tail and \(V\) after. For each nonblank \(c\) let \(A_{ij}(c)\) be the matching mass that can emit \(c\) on the next pair of frames. Let \(Z_{ij}\) denote the product of all blank probabilities through the two prefixes. On empty boundaries, take all \(H,V\) zero and \(A=Z\). In the interior,

\[
\begin{aligned}
 H^r_{ij}(c)&=p_i(c)\big(q_j(c)A_{i-1,j-1}(c)+H^r_{i-1,j}(c)\big),\\
 H^b_{ij}(c)&=p_i(0)\big(H^r_{i-1,j}(c)+H^b_{i-1,j}(c)\big),\\
 V^{ar}_{ij}(c)&=H^a_{ij}(c)+q_j(c)V^{ar}_{i,j-1}(c),\\
 V^{ab}_{ij}(c)&=q_j(0)\big(V^{ar}_{i,j-1}(c)+V^{ab}_{i,j-1}(c)\big).
\end{aligned}
\]

The next common emission must differ from every still-live label. Thus, writing \(D(c)=V^{rr}(c)+V^{rb}(c)+V^{br}(c)\) at one site,

\[
 A(c) = Z+\sum_{d\ne 0}V^{bb}(d)+\sum_{d\ne 0,c}D(d).
\]

Sum all four \(V\) states over nonblank symbols at the last cell for \(K\). The initial all-blank paths contribute to the first joint event but never to \(K\) directly. The last sum uses exclusive prefix and suffix sums. Avoiding subtraction preserves even a repeat of mass \(10^{-26}\) beside an almost certain alternative. With \(k\) symbols and lengths \(m,n\) the computation takes \(O(mnk)\) arithmetic and \(O(k\min(m,n))\) working memory. It is exact over the reals. The [CPU implementation](../../../equisymbol/document_eye/ctc_match.cpp) uses binary64 and can lose very small masses.

[Lean](../../../research/formal/PrintedFields.lean) checks existence and uniqueness of this alignment, silent and joint frame conditions, the finite sum over common words, the normalized upper bound and the strict three-frame reversal. The [kernel record](kernel.json) covers 12 declarations. It does not certify the compiled implementation, the detector or the shortlist. [Executable tests](../../../tests/test_ctc_match.py) independently enumerate all pairs of collapsed outcomes on 77 small input pairs, then exercise ties, deterministic repeats, blanks, broadcast batches and the numerical counterexample.
