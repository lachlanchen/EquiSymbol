# When can a smaller trace be trusted?

[Page model](principle.md) · [Four additional Lean results](../../../research/formal/InkMargin.lean) · [Axiom check](margin-proof.json) · [Integer bounds](../../../research/reading_field/stability.py) · [Independent tests](../../../tests/test_reading_field_stability.py)

A high-contrast title shared by two crops may dominate both. Making the entire winning rectangle darker and the entire rival lighter at the same time asks those common sites to take two values. One can test a sharper margin at almost the same cost.

## One adverse field

Fix an index $c$ of a selected region $S$ and bounds $e_i\ge0$ for changes of the logits $x_i$ at each site. Replace each $x_i$ by $x_i-e_i$ inside $S$ and $x_i+e_i$ outside. The selected region remains a strict winner for **every** admissible field if and only if it remains a strict winner at this one field. This even holds for families of regions of different shapes or sizes.

Indeed, compare unnormalised weights. Common sites contribute zero to the difference of the two sums. Every site of $S$ outside the rival makes its smallest contribution at the lower extreme. Every rival site outside $S$ makes its most adverse contribution at the upper extreme. These choices work simultaneously for all rivals. The adverse point itself belongs to the allowed box. Lean checks both directions and the counterexample when a rival reaches or exceeds the selected weight. The box can overstate the possible errors of a shared neural projection.

## Test fixed before looking at transfer answers

For each of the 2,801 questions at each scale, take the actual Field crop, the actual two rows of scaled float32 dot products and the exact learned float32 coefficients. Compare the ideal real laws formed from those stored rows and their binary16 conversions. Coefficients and geometry stay fixed. Keep the inference decision even when a certificate cannot be obtained. Also count the older whole-window sufficient test, under the same bounds. This is a storage diagnostic. It is independent of the answer key. It does not certify a model using half-precision weights in place of the backbone, a change of print, or the language answer.

Represent the binary16 change at each site exactly as an integer in units of $1/X$ for $X=2^{24}$. At each head take the maximum absolute conversion error per row, round upwards in those units, then add the two maxima. These give the integer bounds $E_h$. The input and its rounded neighbour are dyadic. When nonzero both are within a factor of two, so their difference is exact in binary64. The audit checks the range.

Round the two coefficients to integers $W_h,V_h$ in units of $1/A$ for $A$ a power of two. Take the largest exponent from 30 down to zero with a worst-case absolute dot-product bound below $2^{56}$. Check before integer multiplication and require enough room for all nine neighbours. With $M_h$ the largest absolute integer change of a site at that head, an upper bound for the entire logit error in units of $1/(XA)$ is

$$
1+3\sum_h M_h +\sum_h (|W_h|+2|V_h|+3) E_h .
$$

One unit covers flooring the average. The direct coefficient costs at most one unit times the change, the surround two. For the second sum use the [head bound](principle.md) with the same allowance for coefficient rounding. The first two terms already cover the binary16 real law. The full sum covers both.

Subtract a common maximum. For a uniform radius $B$, equivalent adverse weights multiply winning sites by $\exp(-2B)$ and leave others alone. Enclose each exponential between integers in units of $2^{-53}$. For $0\le z<60$ use the alternating series for $\exp(-z/2^{18})$ through degree three below and degree two above, followed by eighteen squarings with outward rounding at 80 fractional bits. For larger $z$ the bound $e>2$ suffices. The accepted test gives every winning site its lower integer weight, every outside site its upper integer weight, then compares all window sums with the **same** weights. This is conservative even for overlapping regions. The earlier test uses upper weights throughout each competing rectangle. Report both counts. Failure to certify can result from a tie, coarse bounds or correlated perturbations that the box does not capture.

The Lean theorem is a statement about real sums. The separate arithmetic implementation is tested against exact rational fields, high precision exponentials and exhaustive corner perturbations. It has no formal refinement proof connecting Python to Lean.
