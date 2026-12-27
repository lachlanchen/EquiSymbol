# What a lower interval loss means

[Lean source](../../../research/formal/WholeIntervals.lean) · [Kernel and axiom check](proof.json) · [Training objective](../../../research/whole_intervals/events.py) · [Experimental question](protocol.md)

Let $s_i,e_j>0$ be exponentials of the two endpoint scores. One crop has mass $s_i e_j$. Write $F$ for the sum over all endpoint pairs, $Z$ for the sum over legal intervals, $A$ for the sum over all labelled occurrences in the visible window and $a$ for the mass at the supplied position. The two independent endpoint normalizers multiply to $F$. In nats, before dividing by two or adding the competitor term,

$$-\log(a/F) = -\log(A/Z)+\log(F/Z)+\log(A/a).$$

Both correction terms are nonnegative. At fixed weights a change to the event objective can improve the reported negative log likelihood simply by conditioning on legality and counting duplicates. The comparison therefore measures served crops in exactly the same decoder. The implementation sums only 128 possible lengths per left endpoint. Tests compare its scalar and backward pass with enumeration and include a one-position passage.

## When does the best address have the right answer?

With $m$ accepted locations, a sufficient condition is $A>m(Z-A)$. If a wrong crop won, every accepted location would weigh at most the largest wrong crop, which in turn weighs at most $Z-A$. Summing over the accepted locations contradicts the condition. In terms of the conditional answer probability the threshold is $m/(m+1)$. A tie with one wrong location and $m$ equally weighted correct locations realizes equality. At masses 30, 30 and 40 the correct answer has a majority yet the wrong crop wins. This certificate assumes correct segmentation, address membership and rendering.

## A price for ignoring the question

Consider two disjoint answer events on the same visible passage. Their masses can change with the question. If the ratio stays fixed at $a/b$ and the correct choice reverses between questions, the product of the two correct conditional probabilities is

$$\frac{a}{a+b}\frac{b}{a+b}\ \leq\ \frac14.$$

Thus their two unweighted conditional losses cost at least $\log 4$. A common preference for a passage location or answer can change a single log odds. Additive offsets specific to a question or answer cancel from the difference between the two questions' log odds. The bound concerns reciprocal competitors on common support. The training procedure can have one-way competitors and different crops, so this is not a corpus-wide lower bound.

Lean 4.12 verified nine results for the finite laws above. The [independent fixtures](../../../tests/test_whole_intervals.py) check the numerical implementation, which uses floating-point arithmetic. The proof does not certify floating-point training or an increase in reading accuracy.
