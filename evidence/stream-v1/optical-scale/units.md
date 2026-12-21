# Choosing units for the optical average

[Plan](protocol.md) · [Proof](../../../research/formal/OpticalScale.lean) · [Lean kernel check](proof.json)

A reader looking at one blurry mark may have evidence for thousands of letters. It knows which is most likely, but its next layer can use the average appearance over all the alternatives. The optical system therefore computes one partition function, a choice of a spelling, explicit probabilities for the marks in the question and an average visual vector. These have different sensitivities to scale.

## An exact identity

Use the [online normalizer](https://arxiv.org/abs/1805.02867) with block maxima. For a fixed pixel address, write $M$ for the maximum so far including this block, $p_i=\exp(s_i-M)$ for its weights, and $v_i$ for one coordinate of the table. The previous numerator gets multiplied by $c=\exp(M_{\rm old}-M)$. The partition function is $Z=c Z_{\rm old}+\sum_i p_i$. With any positive $b$ the updated mean is

$$
\frac{c N_{\rm old} + b^{-1}\sum_i (b p_i)v_i}{Z}.
$$

The factor is confined to the matrix product. The partition function, visual candidates and matches to the question keep their original scale. The calculation resembles [loss scaling](https://arxiv.org/abs/1710.03740). Here the target is a forward average at inference. We know a lower limit for every nonzero product, even at a new image.

## Why cancellation is harmless for the range calculation

Every finite [binary32](https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/lang/Float.html) weight lies on the grid $2^{-149}\mathbb Z$. The stored visual coordinates can each be represented as a [binary16 number](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html), so they lie on $2^{-24}\mathbb Z$. The program checks this and the unit bound on absolute values. Both operands are used as binary32. Before rounding, products must be multiples of $2^{-173}$. The lower edge of the normal binary32 range is $2^{-126}$. A factor of at least $2^{47}$ moves even the first tick to that edge.

Take $b=2^{64}$. Every exact product now lies on the grid $g\mathbb Z$ with $g=2^{-109}$. This grid is closed under addition of either sign. It is also closed under rounding to the nearest value at a binary spacing $h$. If $h$ divides $g$, the input already lies on the target grid. If $g$ divides $h$, every possible output lies on the input grid. This covers ties in either direction. Thus a nonzero partial sum cannot enter the subnormal range even when signs almost cancel.

To check the other end, let $u=2^{-24}$. A computation with $m$ leaves and at most $d$ roundings along any path has magnitude at most $mb(1+2du)$ for $d\leq2048$, provided each rounding increases magnitude by a factor at most $1+u$. The step follows from $(1+u)(1+2du)\leq 1+2(d+1)u$ when $2du\leq1$. With 1,024 leaves this gives at most $2^{75}$. The formal calculation permits fused operations and separate products and sums.

## Scope of the proof

The Lean results concern the change of units and a tree of arithmetic operations with these explicit rounding assumptions. They leave CPU instructions and the matrix library to measurement. The exponentials can already have rounded to zero, a processor can flush subnormals, and undoing the scale can produce a subnormal. The two computations can round differently. For example, take two weights equal to the smallest positive binary32 number and two values equal to one half. With separate ties-to-even product rounding, both products round to zero. Multiplying at the larger scale first recovers their sum as one tick. The [replay](protocol.md) tests the answers and intermediate coordinates separately.
