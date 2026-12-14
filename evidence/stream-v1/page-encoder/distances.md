# Which drawing is closest to a prediction?

A pixel mean and a likely name answer different questions. Consider a single pixel whose ink intensity is 0, 60 or 90 on 49, 21 and 30 occasions respectively. The most frequent value is 0. Its squared error exceeds that of 60. This remains possible with well calibrated probabilities.

For a finite family of reference drawings $v_i$, let $w_i$ be the conditional probability of drawing $i$ and $m=\sum_i w_i v_i$. Write $L(a)=\sum_i w_i\|v_i-a\|^2$. Expand both squares to obtain

$$L(b)-L(a)=\|m-b\|^2-\|m-a\|^2.$$

Consequently the closest available drawing to the true conditional mean attains the lowest expected squared error among available drawings. This statement does not assume independence of pixels. In the encoder experiment the training objective combines pixel error with supervision for symbol names. No optimality or identification of its outputs with the true conditional mean follows from the identity.

## Can a change of shade change the answer?

Quantize each pixel of an observed drawing $p$ to its nearest multiple $q_j$ of 17. All original bytes giving the same quantization form a box. Its endpoints $l_j$ and $h_j$ are $q_j-8$ and $q_j+8$, clipped to the byte range. For incumbent $a$ and rival $b$ the cost difference at $x$ is

$$D_b(x)-D_a(x) = \sum_j \left[b_j^2-a_j^2 + 2x_j(a_j-b_j)\right].$$

Each summand attains its minimum at $l_j$ when $a_j\ge b_j$ and at $h_j$ otherwise. Both endpoints are representable. Compare the minimum to zero for every rival. An earlier rival requires a positive gap and a later one only a nonnegative gap when ties favour the earlier row. Failure supplies a physical counterexample. This test resolves the full box with one corner per rival, including boxes containing repeated drawings. The corner can depend on the rival. A certificate gives stability for this observer only. Even a wrong name can be stable.

The [Lean development](../../../research/formal/StreamPage.lean) and [axiom record](../theory/page.json) cover the risk identity, an example with different decisions, integer endpoints, worst corner and both directions of the test. The [implementation](../../../radial/stream_picture_check.py) computes corners with signed integers. For nearest search the sum of 256 byte squares and every dot product is below $2^{24}$. Subtracting twice the dot from the reference norm first keeps the intermediate difference between negative query norm and reference norm. Full binary32 can represent each required integer. The [tests](../../../tests/test_stream_picture_check.py) compare PNGs, distances and ties, all 256 shade classes of input bytes, and exhaustive enumeration of two-coordinate boxes. The proof is about the mathematical algorithm. It does not verify compiler kernels or human reading.
