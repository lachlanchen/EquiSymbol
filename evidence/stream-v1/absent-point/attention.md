# How to identify a change inside the pointer

The two subjects can occupy the same location in a sentence. The camera can therefore read both correctly while the network still uses the same attention vector. In a third copy the glyph disappears. Does the network reserve probability for this case? This secondary calculation was fixed before selecting the new subjects. It does not change the decision in the [main test](protocol.md).

Let \(q\) be the last site's probability on the empty copy and \(r,t\) the corresponding probabilities on the two intact images. Regard the last site as a special address in this calculation. Form the product \(L=q(1-r)(1-t)\). It is a score for the three intended assignments, with the intact assignments coarsened to every other site. It does not require a sampled decoder.

If all three crops give the same probability, the product cannot exceed \(4/27\). The polynomial remainder is \(4-27q(1-q)^2=(4-3q)(3q-1)^2\). For arbitrary crops a large value has a quantitative implication,
\[
  L-4/27\le (q-r)_+ + (q-t)_+ .
\]
The right side is bounded above by the total variation distances from the empty distribution to each intact distribution, added together. Thus a large excess certifies a minimum change in the learned attention itself. Both inequalities and attainment are checked in [Lean](../../../research/formal/AbsentPoint.lean).

A last address can still move when the network predicts an offset. We check the actual coordinates on every image. Only on an empty location does a majority at this site preclude a returned title under the existing joint rule. We report the triplet count, high products, masses and displacements, and the number of those cases with two correct visible answers and an actual abstention. Count each pair once per language and direction and use only standard print. Tiny overshoots at exactly the threshold are left undecided within \(10^{-10}\). These are model probabilities under a controlled replacement. A change can also follow the shift in line layout caused by erasing a character.
