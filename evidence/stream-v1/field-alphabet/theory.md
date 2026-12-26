# Two resolutions of the same writing

On a page with $n$ entries in view, let $U,V$ be the two $n$-row frames from [the first alphabet](../page-alphabet/theory.md). Each has Gram matrix $I-11^\top/n$. Their row spaces are perpendicular. Take $e$ of unit length perpendicular to both, and define

$$
W_i=V_i+e/\sqrt n,\qquad Z_{i,\pm}=(U_i\pm W_i)/\sqrt2.
$$

Use plus to deliver the whole picture and minus to return its glyphs separately. The extra direction fills the missing mean of $V$. The $W_i$ are orthonormal and perpendicular to all $U_i$. The Gram entry for actions $(i,a),(j,b)$ equals
$\delta_{ij}(1+ab)/2-1/(2n)$ for $a,b\in\{-1,1\}$. In particular **any two different actions are exactly $\sqrt2$ apart**. One can withhold the unavailable spelling of a drawing without changing the remaining distances. The remaining vectors need no longer sum to zero.

## Why the split is forced

Start instead with any centred regular simplex on $2n$ operations, normalized to the same distance. Group the operations in pairs in any order. Take the sum and difference within each pair and divide each by $\sqrt 2$. Expanding their inner products gives exactly the Gram matrices of $U$ and $W$, including zero across the two sets. This is an orthogonal change of coordinates in the space of operations. No extra hidden dimensions beyond $2n-1$ are needed. At one row the difference of the two projection scores is $\sqrt2 W_i\cdot q$. A query in the row subspace can alter the row preference without changing this difference. This calculation concerns the linear term. The log odds of the switch add a common bias to the contrast.

[Lean 4 source](../../../research/formal/FieldAlphabet.lean) · [Kernel check](proof.json)

The calculation does not say which orthogonal realization a reader will learn. The control derives $V$ from fixed output directions. The other fit uses physical evidence from each visible payload. The measured row frame is used both to score the action and to carry the returned decision into the next position. Both methods give the same number of choices on each page. An additional score for stopping has no direction. The learned switch adds log probabilities to the ordinary row scores. The final competition is normalized across all available scores and stop. Masking and the projected terms can change total row probability.

## What reaches the reader

The book can supply an anonymous strip of letters in addition to a single rectangle. When a source was printed from a field of characters, the motor first puts that field through the native glyph alphabet. It reads these glyphs back, prints the string with the original compositor and checks equality to the source rectangle. Displaying letters then requires only a pointer to this sealed strip. This is an additional source representation. Exact spelling by this route does not measure transcription from a raster alone. The title always comes from the photographed request.

A decision returns one packet containing one original or one fine stream. An empty packet denotes the end. Decode by uniqueness in the **local** bank of complete packets. Preserve every original. Withhold any fine streams whose payloads collide with another option. This makes inverses well defined at a decision boundary. It does not give unique segmentation after flattening. For instance, a two-letter quotation can leave the same flat marks as two consecutive one-letter quotations. The reader retains per-decision boundaries and reads the actual issued bytes at each step.

At each position the fitted layers see the final request state plus $0.75$ times its norm in the recovered direction. This position is appended after the previous ones. The lower layers only process the illustrated prompt. Although the fit reuses a cache from a longer task, it copies just the prompt rows, overwrites every response state and constructs the new positions afresh. A test replaces cached response entries with nonfinite values and their positions with negative indices. Both pass-through tensors stay unchanged. Independent capacity, address and output checks are needed in addition to the real-valued proof.
