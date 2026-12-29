# What can predicting an erased field teach a reader?

The [receipt experiment](protocol.md) asks a network to infer the visual representation of a line from the positions and surviving local observations on a page. Its loss has a geometric interpretation that gives a testable limit on what it can teach.

Take a scalar coordinate of the teacher's vector at each of the 24 sites of a page. Subtract its average across the page. Adding the same value to that coordinate everywhere on the page leaves every residual unchanged. This removes a site-independent additive signal. A change of typeface or illumination can also change the difference between sites and survive this step. Unit normalization after centering need not preserve a zero page average.

The student sees every rectangle. At a hidden site the local feature and the detector attributes are set to zero before page attention. Holding the geometry fixed, any two arrays that agree at all visible sites therefore give the same masked input. An overlapping visible band might contain the same ink. This intervention removes a direct feature path and leaves such correlations intact.

## A measurable limit

Fix the visible evidence. Let $y_1,\ldots,y_n$ be unit targets compatible with that evidence, counting repeats, and let $u$ be a unit prediction. Set $R=\sum_i y_i$. The summed loss is

$$L(u)=n-u\cdot R.$$

When $R=r v$ for a unit vector $v$ and $r\ge0$, the excess loss is exactly

$$L(u)-L(v)=\frac r2\|u-v\|^2.$$

A large resultant rewards an aligned prediction. If the targets cancel, every direction gives the same loss. For example, two equally plausible fields with opposite normalized signals give no directional information. A target drawn from another receipt can still have a nonzero resultant if site order predicts the type of line. This motivates the second control that runs the same prediction computation with zero weight. The statements cover exact arithmetic and unit vectors. The implementation guards near-zero norms, which can produce shorter vectors.

## Where the clock starts

Let $s$ and $b$ be the two total reading times from prepared pixels, and $d_s$ and $d_b$ their respective image decoding times over the same photos. With positive small-reader time, the speed ratio starting at compressed input exceeds 100 exactly when

$$100d_s-d_b < b-100s.$$

A common strictly positive decoding cost reduces any speed ratio above one. Application reports therefore retain the decoding time per photograph and give both comparisons. The timing condition alone says nothing about accuracy.

[Lean source](../../../research/formal/HiddenLine.lean) · [Nine checked results](kernel.json) · [Learning and masking tests](../../../tests/test_hidden_line.py)
