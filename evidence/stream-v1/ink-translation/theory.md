# Which state must survive a visual round trip?

[Lean source](../../../research/formal/InkTranslation.lean) · [Checked declarations](kernel.json) · [Physical feedback](../../../equisymbol/ink_translation/pen.py) · [Predictive loss](../../../equisymbol/ink_translation/model.py) · [Comparison](protocol.md)

## From a visible mark to the next action

Let a decoder propose either a mark address or a stop. Its state includes the page representation and the history cache. At an address *a*, paint *p(a)*, then advance the decoder with the observed address *r(p(a))*. Write the pair consisting of the emitted glyph list and a Boolean indicating a natural stop. Exhausting the budget sets the Boolean to false, even when the last mark is punctuation.

If *r(p(a)) = a* for every address, the palette is injective. For every budget and every initial state, the visible output is the address decoder's list mapped through *p*, with the same stop bit. Induction works because the two transitions take exactly the same argument. It permits arbitrary dependence on the prefix. The model can read its written strip as input without going through a display string.

This result also sets a limit on novelty. A lossless change of representation alone gives identical decisions to a direct address recurrence. The empirical questions concern the choice of physical alphabet, robustness of the source path, learned probabilities and reuse of actual marks. In a controlled intervention, replacing a mark by another image with the same readback leaves the continuation unchanged. If two readbacks induce different next actions and there is at least one step left, the visible suffixes differ. One may be empty. The [intervention](evaluation.md) keeps the changed glyph itself outside this comparison.

These statements assume a deterministic transition. They do not imply identical floating-point choices between two processors or batches. They assume the accepted display images have an inverse on the model's palette. Unnamed source marks can survive in the source file without acquiring an English interpretation or being writable by this head.

## A margin for a clean and a damaged reading

At an aligned span let *x* and *y* be unit-normalized averages of the clean and damaged runs. Write *e = 1 − x·y*. The discrepancy identity is ‖x − y‖² = 2*e*. Consider a linear decision on those averages. Let *w* be the winner's weight minus a rival's weight and *b* the bias difference. A positive clean margin *m = w·x + b* stays positive if

$$
2 e \lVert w\rVert^2 < m^2 .
$$

Cauchy–Schwarz bounds the adverse change by the square root of the left side. Check the condition against every rival to preserve a strict winner. Both vectors must be normalized, with a separate check for zero or numerically clamped norms. This is a per-example condition.

A decoder can also attend to individual locations. Two positive values *a < b* give identical pooled summaries in the orders (*a*, *b*) and (*b*, *a*), with opposite signs for the first value minus the second. Even exact alignment of normalized means can miss such an order reversal. The writer uses positional cross-attention. Its held-out translations therefore need their own comparison.
