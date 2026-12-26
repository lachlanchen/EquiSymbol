# What the two rotations protect

[Study plan](protocol.md) · [Kernel source](../../../research/formal/ReadingRotation.lean) · [Axiom audit](proof.json) · [Software](../../../equisymbol/visual_dialogue/reading_rotation.py)

Two reading histories have normalised states $x$ and $y$ at the same point in a decoder. Can a small update turn their directions towards different existing projections without changing their separation at that point?

In real arithmetic the answer is yes. **Plane** centres its second vector perpendicular to a learned unit vector. It adds a combination $Au+Bv$ with $A=2(-sp-q)/(1+s)$, $B=2(p-q)/(1+s)$, where $s=\langle v,v\rangle$, $p=\langle x,u\rangle$, $q=\langle x,v\rangle$. There is no division by the norm of the second vector. Setting that vector to zero gives exact identity. Expanding two transformed histories gives
$$
\langle R x,R y\rangle=\langle x,y\rangle,\qquad
\|R x-x\|^2=4(sp^2+q^2)/(1+s).
$$
The first identity and polarisation give preservation of all local distances. **Tile** achieves the same property by four successive changes of disjoint coordinate pairs. Its pair update is a rational rotation. Each stage requires a pairing that counts every coordinate once. The software uses the two values of one bit in a 16-channel address. The proof allows the pairing to change between stages.

## A test on the receiving weights

Take a row $b$ of the next projection, or the difference of two rows. For a positive original preference $m=\langle b,x\rangle$, Cauchy–Schwarz protects the preference if $\|b\|\,\|R x-x\| < m$. Plane permits a more specific test because most directions cannot move. Write $P=\langle b,u\rangle$ and $Q=\langle b,v\rangle$. The identity
$$
(A^2+sB^2)(sP^2+Q^2)-s(AP+BQ)^2=(AQ-sBP)^2
$$
gives the sufficient condition $(A^2+sB^2)(sP^2+Q^2)<s m^2$. This formulation stays defined even at initialisation, when the direct identity argument applies. Negative preferences use $-b$. Ties receive no assurance. The inequality permits a check using just four scalar projections per input and weight row. It cannot establish the sign of a complete answer after the later nonlinear blocks.

As a numerical check, use the **first training microbatch**, up to its first 64 flattened positions including padding, with 64 evenly spaced rows starting at row zero of the next query or feedforward gate projection at each site. Count absolute margins exceeding each bound in float64 on that site's actual input, with the direction of the row chosen by the original sign. Report the extra signed-score discrepancy between the exact-form calculation and the actual stored, rounded activation. Test also with its absolute value subtracted from each margin. This uses an observed rounding error. It is a numerical check of a local argument, not a floating-point proof or a measure of useful replies.

The proof covers real-vector maps with their stated hypotheses. Normalisation, attention, rounding, the rest of the decoder and the images that enter it can all change what is eventually written.

Checked with Lean 4.12.0 and the project's existing mathlib build. Reproduce with `python -m research.check_stream_theory ReadingRotation`. The checker appends an axiom query for each declaration and rejects any unapproved dependency or warning.
