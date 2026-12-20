# What a better score for order can mean

[Prediction experiment](protocol.md) · [Lean derivation](../../../research/formal/TranslatedOrder.lean) · [Checked declarations](axioms.json) · [Measured terms](../../../research/paired_meaning/prediction.py) · [Numerical checks](../../../tests/test_paired_meaning.py)

A word order test can be solved by a model that always prefers the usual order, regardless of which translation the question requires. The loss used for training can improve on **every row** while the probabilities assigned to individual translations stay exactly the same. We therefore measure the gain on the orientation and the gain on the translation separately. Neither measures the ability to write an answer from scratch.

## Two halves

Let $g$ and $h$ be the common and signed means from the [predictor](protocol.md). The two reconstructed half averages are $g+h$ and $g-h$. A permutation of contextual rows that exchanges the two sides fixes $g$ and negates $h$. A fixed central row has sign zero. These facts apply before centering the batch and normalizing the two target components. Applying the same exchange throughout the batch also negates the centered signed component. A single comparison at inference in the auxiliary task exchanges the signs **after** computing the two components. Moving words on a real input page would also change the contextual states.

## The price of distinguishing orientation

For one query and $n$ candidates put $w_i=\exp(a_i)$ for its common score and $r_i=\exp(b_i)$ for its order score. Including the two signs gives the unnormalized masses $w_ir_i$ and $w_i/r_i$. Write

$$
C_i=\tfrac{1}{2}(r_i+r_i^{-1}),\qquad Z=\sum_i w_i,\qquad
U=\sum_i w_i C_i .
$$

The extra mass $U-Z$ is $\sum_i w_i(r_i-1)^2/(2r_i)$. It is positive if any order score is nonzero. Every alternative contributes to the normalizer. For the true index $j$ the following are exact statements holding the common scores fixed.

| Event | One common score, both signs | With order | Strict gain if |
|---|---:|---:|---|
| Correct index and forward sign | $w_j/(2Z)$ | $w_j r_j/(2U)$ | $r_j>U/Z$ |
| Correct index, either sign | $w_j/Z$ | $w_j C_j/U$ | $C_j>U/Z$ |

For instance, take $r_i=2$ for every candidate. Then $U/Z=5/4$. Forward success gains a factor $8/5$ everywhere while translation identity gains nothing. More generally every marginal is unchanged exactly when all $C_i$ coincide. If the sign is a fair independent coin, the geometric mean of the two directed probabilities cannot exceed the score without order. This is the product inequality in `unknown_order`.

The measured joint log gain splits into an identity term $\log C_j-\log(U/Z)$ and a sign term $\log r_j-\log C_j$. These use the same common scores before and after adding order. They diagnose one update's incentives. Comparing separately trained writers also includes changes to the common representations. The test on unseen translations measures that larger effect.

## Check the implementation

The real arithmetic results quantify over any finite candidate set with a true member. The eight executable checks include a hidden alternative with the same mean, a shared middle mark, ignored positions, reversal, constant and varying scores, and gradient isolation of the detached predictor. A scalar reconstruction of the equal-content example gives the forward loss $\log(1+e^{-2m}+3e^{-4m/3}+3e^{-2m/3})$ with $m=5\sqrt{3}/2$. The code also compares the identity component to direct marginalization of a normalized distribution in double precision. The kernel check covers the identities. It does not verify CUDA rounding or imply improvement in generated language.
