# Why add half the embedding norm?

An illustrated answer needs the reader to keep its address and receive the artwork. Let $e$ be the input vector for the address, including the digit. Let $v$ be the added return vector. The [rule](method.md) ensures $4\|v\|^2\le\|e\|^2$ in real arithmetic.

Write $p=\|e\|^2$, $b=\langle e,v\rangle$ and $t=\|v\|^2$. The bound on the angle follows from

$$4\langle e,e+v\rangle^2-3\|e\|^2\|e+v\|^2
=\tfrac14(4b+p)^2+\tfrac34p(p-4t)\ge0.$$

For nonzero $e$ the dot product is positive and the new norm is at least half the original. Thus a return can turn that input by at most 30 degrees. The guarantee ends at the input. Later blocks can suppress or magnify a difference. In particular, preservation of the nearest embedding would require additional separation.

[Fourteen results in Lean](../../../research/formal/VisualReturn.lean) cover the norm and angle bounds and the [crossed comparison](crossed.md). If $A$ denotes the address contrast, $V$ the visual contrast and $I$ the interaction, the two matched and opposed margins are $2(A+V)$ and $2(A-V)$. A label bias common to all four states cancels. The visual input favors the corresponding label at **both** addresses exactly when $V>|I|$. A zero average alone could hide opposite preferences at the two addresses. Both visual effects vanish exactly when $V=I=0$.

The [kernel replay](proof.json) checks the algebra. It does not certify the floating-point implementation or the quality of generated captions.
