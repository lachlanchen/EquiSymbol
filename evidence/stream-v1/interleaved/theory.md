# When can a picture convey more than its index?

[Engine](engine.md) · [Lean source](../../../research/formal/StreamInterleaved.lean) · [Kernel audit](../theory/interleaved.json) · [Evaluation code](../../../research/grade_stream_interleaved.py)

Two drawings can look alike yet deserve different answers. Conversely, the same sign can have several legitimate shapes. The model therefore uses exact RGBA identity for recovering an image and a learned continuous descriptor for comparing shapes. It need not decide on a Unicode character to copy a mark.

**An observable upper bound.** Group requests by every input token, including punctuation, order and prompt language. Suppose every member has eight different key drawings, eight unrelated values and one new query. No value is canonically spellable. Returning exactly one of the values requires a valid address. Within a group let \(n_j\) count the requests for which row \(j\) is right. A decoder seeing only the common token sequence can produce a distribution \(p_j\) over row selections. A refusal, an extra word or an invalid string consumes mass, so \(\sum p_j \le 1\). The expected number of correct answers satisfies

\[
  \sum_j n_j p_j \le \max_j n_j .
\]

The group mode attains the bound. Sum these maxima to obtain a ceiling for any token-only policy on this panel, even one trained on the answers. The [scorer](../../../research/grade_stream_interleaved.py) derives each correct address from the selected raster and original table, counts occurrences by input digest and checks whether responses really were invariant. This comparison covers the input encoding in the study. A language model with learned vision or an external recognition service has more information.

For an exchange with different gold rows \(a,b\), let the two output laws be \(p,q\). Then \(p_a+q_b-1\le p_a-q_a\). A paired success above one in expectation requires a change in the output law. A changed answer alone may still be wrong.

**A safe interface.** For each distinct picture add the probabilities of its source occurrences. The result conserves probability and commutes with a renaming or permutation. Pooling cannot increase the sum of absolute errors. If the probability gap between two pictures exceeds that total error, their order cannot be reversed by the perturbation. The argument needs the actual margin. A small numerical error alone gives no guarantee at a tie.

The field proof uses orthonormal rows and finite sums. It shows that decoding a projected key field gives exactly the ordinary dot products in real arithmetic. This identity supplies an internal intervention point. It also rules out a claim of increased capacity simply from rotating the coordinates. The [kernel audit](../theory/interleaved.json) checked 13 declarations with Lean 4.12.0. Floating-point agreement, input validity and free generation require separate measurements.
