# Which computations can be reused between visual decisions?

[Design](protocol.md) · [Lean](../../../research/formal/VisibleSteps.lean) · [Audit](axioms.json) · [Execution](../../../equisymbol/visual_steps.py) · [Tests](../../../tests/test_visual_steps.py)

A stroke writer reads a sequence of actions. Some actions draw new pictures. Others copy visible intervals, including marks that have no spelling. The next decision receives the actual pictures and the interval width. It cannot in general use a token for the visible interval. Changing a single letter inside it can change the rest of a reply.

## Keep the history in place

For a single head, let $A$ be the valid slots among the allocated slots $S$, and let $w_i$ be the exponential of the scaled score. Each coordinate of attention is

$$
\frac{\sum_{i\in S} [i\in A] w_i v_i}{\sum_{i\in S}[i\in A] w_i}
=
\frac{\sum_{i\in A} w_i v_i}{\sum_{i\in A} w_i}.
$$

The first lemma proves this identity whenever $A\subseteq S$. A live history includes the beginning mark, so the denominator is positive. For self-attention, step $t$ first writes the current key and value at $t$, then reads through $t$ inclusive. The second lemma proves that if two memories agreed before $t$, overwriting that slot puts the two prefixes in agreement up to and including $t$. For cross-attention the active set is the original page mask. Extra storage cannot add evidence. The implementation also clears old buffers between pages. The argument assumes finite operands. In machine arithmetic, masking does not make arbitrary NaNs safe.

## Bound the drawings before committing a stroke

Write a drawing's log score as a root score plus the log of its conditional probability inside that group. The second summand is nonpositive. Inspect all direct drawings and the four groups with the largest root scores. The fifth root bounds every unexamined leaf. If the winning score $b$ exceeds that frontier $f$, no unexamined group can have a winning drawing, even a tied one. The earliest physical address among all maxima is therefore available. A strict comparison matters. When $b=f$, a hidden group with just one picture could win by address.

If $e$ bounds the absolute numerical discrepancy at **both** the incumbent and the frontier, $b>f+2e$ suffices. The two bounds and the exact statement about all ties are proved in `outside` and `full_modes`. The implementation uses the strict computed comparison and returns to the complete search on an inconclusive result. It uses the original address calculation for a lift. No floating-point error budget is assumed for changing attention dimensions. An empirical comparison on the original requests must precede any claim about equivalent outputs on the device.

## Preserve the visible history

The final theorem, `replay`, relates different history representations. At each committed boundary both procedures must either stop, or choose the same event and preserve the relation on states. By induction their entire event lists agree at any finite cap. Include in an event the original drawing or lifted interval, and include the remaining output width in the state. This is why a tentative picture in the fast program can be overwritten, but must never reach the next step until resolved. The theorem is conditional on the transition property. It does not verify the CUDA kernels or imply that an emitted answer is correct.

The two-layer tests cover edited and restored prefixes, stale slots, a source without usable marks, ties among and within groups, a partial last group, all event types, the width limit and the event cap. The [eight-layer check](../../../research/visual_steps/preflight.py) starts from the training initialization. Forcing the event bias exercises even rare paths and has no interpretation as a language score.
