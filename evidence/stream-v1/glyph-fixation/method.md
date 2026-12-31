# One missing location in the supervision

The annotation gives a point on the question strip. It says nothing about which image window predicted it. A point in the overlap of two windows can be reached by either offset. For window $i$ write $p_i$ for its probability, $x_i$ for its predicted point and $y$ for the measured point, in pixels. The loss on a prediction with centre $x_i$ uses

$$
k_i=\exp(-\|x_i-y\|^2/32),\qquad z=\sum_i p_i k_i,\qquad r_i=p_i k_i/z.
$$

At the fixed four-pixel scale this is a [mixture density](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/) on the plane. The density at $y$ is $z/(32\pi)$. The objective uses $-\log z$ and omits only an additive constant. Moving probability between windows which hit the same point leaves this term unchanged. Predicting the [expected point](https://arxiv.org/abs/1801.07372) under two separate modes can put the estimate in a gap between letters.

For positive fixed weights $q$ summing to one, the adjusted fixed-assignment loss equals

$$
\sum_i q_i\big(\log q_i-\log p_i-\log k_i\big)
= -\log z+D_{\rm KL}(q\parallel r)\;\geq\;-\log z.
$$

The inequality uses $\log t\le t-1$. At equality the targets can follow the windows that predicted the right pixel. The derivative of the marginal loss with respect to each pre-softmax logit is $p_i-r_i$. The original training objective uses a smooth absolute error on offsets. The identity above applies to the stated Gaussian cost. We keep half the original objective to limit loss of supervision on uncertain windows.

## What can the training measurement guarantee?

The pointer actually examines eight windows, keeping their original mass. Let $u$ be the discarded mass and $g$ the mass of examined windows which land strictly within distance $R$ of the target. Put $c=\exp(-R^2/32)$. The response at any remaining window is at most $c$, whence

$$
z\le c+(1-c)(g+u).
$$

If $z>c+(1-c)(1/2+u)$, the examined good windows have a strict majority. Equality is insufficient. Place half the mass and all discarded mass exactly on the point and the remainder at distance $R$. If all good windows read the right name, their votes alone then suffice under the strict inequality. An accurate landing need not read a damaged glyph correctly. Nor is $z$ observable without the annotation. We check this sufficient condition at eight pixels on the first 192 training pictures of each bank. We measure actual answers separately.

The [Lean module](../../../research/formal/PhysicalFixation.lean) proves normalization, the decomposition, its bound, invariance at one point, the envelope test and the threshold example in real arithmetic. The envelope argument works with any bounded response meeting the stated premise. [Kernel receipt](kernel.json) · [Implementation](../../../research/glyph_fixation/attention.py) · [Gradient and pairing checks](../../../tests/test_glyph_fixation.py).
