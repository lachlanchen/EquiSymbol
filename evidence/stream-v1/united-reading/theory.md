# What the masked page has to predict

A span has two physical addresses, one for each boundary. A printed alternative has the same address twice, at the start of its panel. This convention makes the score additive in both cases. It also separates what a single reader can learn about the two tasks from what it must still acquire from the pixels.

**Proposition.** On any finite set of permitted crops, two intact teachers give the same cross-entropy for every pair of student score vectors if and only if the two left marginal vectors agree and the two right marginal vectors agree. This includes a teacher with arbitrary dependence between its two boundaries. It makes no assumption of independence between words.

For a teacher distribution $p$ on permitted crops $S$, expand the student log probability in temperature-scaled logits $s,e$ and collect equal addresses.
\[
-\sum_{a\in S}p_a\log \frac{\exp(s_{L(a)}+e_{R(a)})}{Z}
= \log Z - \sum_i p_{L=i}s_i - \sum_j p_{R=j}e_j .
\]
The teacher contributes just the final two terms. Conversely take one nonzero coordinate of either vector. The log partition cancels between teachers, exposing the mass of the corresponding event. The score gradient is the difference between student and teacher marginal masses per coordinate, divided by temperature in unscaled coordinates. The gradient claim follows by ordinary differentiation. The [Lean file](../../../research/formal/UnitedReading.lean) checks the finite identity and converse. The [tests](../../../tests/test_united_reading.py) compare the gradient to enumerated crops on small arrays in double precision.

At a width of 512 with all coordinates legal and a length ceiling of 128 there are 57,408 crops. A teacher signal of two 512-vectors has 1,024 entries. The [implementation](../../../research/united_reading/transfer.py) evaluates sliding windows for each marginal, reversing the direction and exchanging the roles for the right boundary. It materializes intermediate band scores, and the student still evaluates its full legal partition. The ratio of target sizes describes neither peak memory nor elapsed time.

**A limit.** Consider starts at positions 0 and 1, ends at 2 and 3. Teachers giving the four crops masses $(5,1,0,4)/10$ and $(1,5,4,0)/10$ agree on both marginals while preferring different crops. An interaction score $v$ can distinguish these teachers exactly when $v_{02}+v_{13}\ne v_{03}+v_{12}$. The checked difference in expectation is $0.4$ times that expression. Each separate panel has a unique starting address, so this ambiguity does not arise among choice panels. In the actual transfer experiment both specialists also use additive readouts. The example concerns a richer teacher or an empirical mixture of human readings.

[Lean 4.12 verification and axiom report](proof.json) · [Study design](protocol.md)
