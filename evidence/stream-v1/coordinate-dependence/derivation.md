# Which label margins have to survive a loss of coordinate dependence?

The earlier [parameter comparison](../paired-type/) uses a 128 by 64 array of glyph addresses. A probability $m$ enters the array at a given horizontal frame. Other addresses such as the blank sit outside. Fix the network, input and frame. Write $P$ for its conditional distribution inside the array. Replace $P$ by $Q_{ij}=P_{i+}P_{+j}$. This is an analytical control that still requires the entire array.

Let $D=m(Q-P)$ and $L=\sum_{ij}|D_{ij}|$. Both the row sums and column sums of $D$ vanish. An address outside the array has zero change. When the original best address beats every relevant rival by more than the indicated amount, it remains best after projection.

| Competing addresses | Required gap |
|---|---:|
| Both outside | No change, preserve the old tie |
| Exactly one inside | $L/4$ |
| Shared row or column inside | $L/2$ |
| Different rows and columns inside | $L/3$ |

These gaps are in probability units after multiplying by $m$. A large error conditional on entering the array need not affect an image for which $m$ is small. If an unchanged address already dominates $m$, the original tie rule puts that address first.

## Proof

For any matrix $W$ and row and column potentials $u$ and $v$,
\[
  \sum_{ij}W_{ij}D_{ij}
  =\sum_{ij}(W_{ij}-u_i-v_j)D_{ij}.
\]
The absolute value is bounded by $L$ whenever every coefficient in parentheses has magnitude at most one. We choose potentials for the comparisons the reader actually needs.

1. Set $W$ to four at one address and zero elsewhere. Use row potential two on its row, zero on other rows. Use column potential one on its column and minus one elsewhere. All residual coefficients are one or minus one, giving $4|D_{ij}|\le L$.
2. Apply the first bound twice. Any difference of changes is at most $L/2$ in magnitude.
3. Put three at one address and minus three at another in a different row and column. Give each of the first address's coordinates potential one and each of the second's minus one. The rest have zero potential. All residuals have magnitude at most one. The difference of the two changes therefore has magnitude at most $L/3$.

The constants for the change in a comparison are sharp, even when one of the grids is a product. Take the following two arrays $B$ of side $n$.
\[
 \begin{pmatrix}1&-1\\-1&1\end{pmatrix},
 \qquad
 \begin{pmatrix}1&0&-1\\0&-1&1\\-1&1&0\end{pmatrix}.
\]
Set $P_{ij}=(2-B_{ij})/(2n^2)$. Its row and column distributions are uniform, so $Q_{ij}=1/n^2$. The first example attains the single-entry and shared-coordinate constants. Comparing the first two diagonal entries of the second attains the disjoint-coordinate constant. These examples concern the size of the change. Sharpness does not require a change of winner.

The [Lean derivation](../../../research/formal/CoordinateDependence.lean) covers marginal conservation, the potential inequality, the three bounds and strict preservation. The [checker](kernel.json) lists all proof dependencies. The [numerical tests](../../../tests/test_coordinate_dependence.py) check both examples and compare the vectorized decisions with individual rival checks. Row and column identities are exact assumptions in the proof. We check their discrepancies separately in floating point.

## From frames to lines

If every frame keeps its winning address, the greedy line retains the same labels, including blanks and repetitions, so it also retains its collapsed transcription. The converse can fail. Changing a frame in a run may leave the same word. For full-line likelihood, we compare the sums of the probabilities of **all** alignments giving the recorded line, using two forward calculations on the [transcript alphabet](../paired-type/likelihood.md). Neither the line probability nor this stability test is an assessment of a free answer.
