# How much of a glyph belongs to a vision cell?

Suppose a small reader sees a mark that may answer a question. A large writer sees a grid covering several magnified strips of the original page. A mark may cross several grid boundaries or disappear at the edge of a strip. To tell the writer where the small reader looked, we need a coordinate shared by both systems.

## Area as a common coordinate

For a source rectangle \(B_i\), let \(a_{ij}\) be the fraction of its area whose image lies in vision cell \(j\). Pull the cell back through each band’s actual resize, including the rounded endpoints and white margin, and intersect with the mark. Width and height can be computed separately. For each band, a single matrix product between the vertical and horizontal fractions then accumulates every footprint. A second product weights the same footprints by the predicted membership \(p_i\). No glyph name appears.

The band planner excludes vertical overlap. Hence \(\sum_j a_{ij}\leq1\) for each mark. Two marks can overlap each other. We count their observations separately. Set \(t_j=\sum_i a_{ij}\) and \(f_j=\sum_i a_{ij}p_i\). Let \(T=\sum_jt_j\) and let \(r=\sum_j f_j/T\) when \(T>0\), zero otherwise. This is the foreground rate among **visible fractions**. The empty margins do not affect it. The calculation concerns geometric footprints. It does not model the tails of an interpolation kernel.

## A unique fit with bounded energy

We want one number per cell that summarizes variation in predicted relevance and tends to zero where the page contains little evidence. The local least-squares objective has a unit penalty for a nonzero message.

\[
 L_j(z)=z^2+\sum_i a_{ij}\big(p_i-r-z\big)^2.
\]

Completing the square gives

\[
 s_j={f_j-r t_j\over 1+t_j},\qquad
 L_j(z)-L_j(s_j)=(1+t_j)(z-s_j)^2.
\]

In particular, the arithmetic rule is the unique minimizer even on white cells. Uniform predictions send nothing. The weighted total \(\sum_j(1+t_j)s_j\) is zero. Each \(s_j\) lies strictly between \(-1\) and \(1\). A stronger bound limits the combined effect across the page.

\[
 \sum_j(1+t_j)s_j^2\le r(1-r)T\le T/4.
\]

For the first inequality subtract the left side from the right. The remainder is the sum over cells of
\(s_j^2+f_j(1-r-s_j)^2+(t_j-f_j)(r+s_j)^2\).
The last inequality follows from \((r-1/2)^2\ge0\). This bound uses only \(0\le f_j\le t_j\). It needs neither independent marks nor a calibrated model. In the writer the displacement is the product of this scalar, the original state’s root mean square and a learned direction. A bound on the scalar alone cannot bound the downstream answer error.

[Lean 4.12 source](../../../research/formal/MarkTransfer.lean) · [Ten checked declarations](kernel.json) · [Numerical implementation](../../../equisymbol/document_eye/mark_transfer.py) · [Footprint, gradient and cache tests](../../../tests/test_mark_transfer.py)

The theorems apply in real arithmetic. The implementation computes footprint fractions in binary64, removes centered residues below \(10^{-14}\), casts the message to binary32 and rounds the displaced hidden state at the writer boundary. The tests compare clipped, nonuniform footprints with direct rectangle intersections and check that the displacement applies only on the original page prefill. The [measured comparison](protocol.md) tests separately whether any answer improves.
