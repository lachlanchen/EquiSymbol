# How overlapping views change a reading

[Inference comparison](protocol.md) · [Lean source](../../../research/formal/FieldCommunication.lean) · [Kernel audit](kernel.json) · [Independent reduction](../../../research/field_communication/memory.py)

A camera may present the same mark twice at a boundary. A distant value might require the extra context. Counting both occurrences as independent evidence gives a different prior to marks near a boundary.

The reader partitions the document part of each window into runs. For mark \(i\), let \(C_i\) be the nonempty set of runs containing this mark across all windows. Write \(g_{ir}=\mathbf{1}[r\in C_i]/|C_i|\) and \(m_r=\sum_i g_{ir}\). The repeated question and padding have no terms. Then

\[
 \sum_r m_r=N,\qquad
 \sum_r m_r f_r=\sum_i\sum_r g_{ir} f_r .
\]

Each mark contributes one unit of base weight. If the copies agree on a mark's write score and value, the resulting slot is exactly the same as for one observation per mark. Apply the identity with \(f_r=e^{a_r}v_r\) and \(f_r=e^{a_r}\), coordinate by coordinate, then take the ratio. Subtracting the same constant from the write scores within the request also leaves this ratio unchanged. A change in the context around a mark may change either feature. Thus conservation of base weight alone cannot promise invariance to moving the camera.

## The direct effect of a memory

Hold the inputs to a single memory fixed. For slot \(s\), let \(L_s>0\) and \(W_s\ge0\) be the total exponentiated weights from the receiving window and all other windows. Let \(l_s,w_s\) be their respective means for one value coordinate, with any finite \(w_s\) allowed when \(W_s=0\). A receiver using read probabilities \(p_s\) changes by

\[
 \sum_s p_s \frac{W_s}{L_s+W_s}(w_s-l_s).
\]

If every difference in this coordinate has magnitude at most \(D\), its change is at most \(D\sum_s p_s W_s/(L_s+W_s)\). This is the change **before** projection. The values can agree even when almost all weight is external. A large external weight cannot by itself identify the evidence that decided an answer.

## The effect on the final answer

Evaluate the same network four times, feeding each intervened state through the remaining blocks and reading the final answer again. The change from closing both connections to opening both is the sum of the early and late changes averaged over both possible orders. Among additive allocations this split is unique if both depths receive the same share of the joint interaction. The interaction can be negative. The allocation uses the real end score and makes no linearity assumption about the rest of the network.

The ten declarations cover these real-valued identities and inequalities. The separate execution check counts each physical appearance by address and compares the actual memory read with a dense double-precision reconstruction. It verifies answer pixels and positions separately. Floating-point operation order, camera accuracy and the utility of a fitted reader are empirical questions.
