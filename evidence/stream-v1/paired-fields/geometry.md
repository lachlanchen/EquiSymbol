# How much of the picture must change the representation?

[Objective](method.md) · [Lean derivation](../../../research/formal/PairSight.lean) · [Nine checked results](proof.json)

A page moved across the display. Did the model follow it? The answer has two parts. The contrast can detect a change in the **representation** even when the model gives a wrong **answer**. Moving a page may also move its edges. A reader could distinguish it by the shape of the grid.

## Correction before fitting

The [method](method.md) gives a lower bound of $\log 2$ nats for *every* row and column of the matching loss if the images have no effect. That step assumes unit vectors. The actual two normalizations have a denominator floor of $10^{-6}$, which also allows shorter vectors. For example, use the same four scalar states $(0.10,1,-0.55,-0.55)10^{-12}$ in both orders. The first row costs 0.605 nats but the mean costs 2.755. The bound below holds for the full objective with arbitrary lengths. We keep the model, normalization, objective, data and decisions as registered.

## A bound on the complete loss

For one field write $x,y$ for the two normalized predictions when the pictures are shown as AB, depending on which page is requested first. Write $s,t$ for the predictions from BA in *page identity* order. Thus $x$ and $s$ are positive partners. For a fixed written instruction, the change of pictures takes $x$ to $t$ and $y$ to $s$. Define

$$
D=\|x-t\|^2+\|y-s\|^2.
$$

For logit $a$ of the true partner and $b$ of its within-field rival, cross entropy is at least $\log 2+(b-a)/2$ by the arithmetic and geometric mean inequality. The two additional candidates can only increase this loss. Summing over the two directions of request gives at least

$$
2\log 2 - 5\langle x-y,s-t\rangle \ge 2\log 2 - 5D/2 .
$$

The second inequality follows by expanding the two nonnegative squares $\|(x-y)-(s-t)\|^2$ and $\|(x-t)+(y-s)\|^2$. The reverse comparison has the same bound. For both fields let $L$ be the mean over all eight queries of the actual four-way matching loss at temperature 0.10. Then

$$
D_0 + D_1 \ge \tfrac{8}{5}(\log 2 - L).
$$

If swapping the pictures has no effect at fixed wording, $D_0+D_1=0$. A loss strictly below $\log 2$ rules this out. The proof uses real arithmetic and never assumes that the model reads correctly. It applies to the receipts. On the passages the written questions themselves change places. Equally, a large loss does not prove blindness.

## A geometry control on every receipt pair

Before fitting or observing any held response, fix one additional input-only test. For all 179 SROIE test pairs, both languages and all eight presentations, compute the final hidden state just before writing, first on the registered inputs and then with every vision sample replaced by white. Keep both original grids, directions, fields, text tokens, lengths and three-dimensional positions. The control still has access to the page outlines. Apply all three terminal readers on the same lower activations. Check the bound after converting the raw states to float64. Separate complete eight-view losses, nearest-partner accuracy with unique maxima, first-token accuracy given the actual prompt only after closing all outputs, and the all-eight free answer measure. The first token can be shared between several dates or totals. A change on this test is not a quality score.

This supplementary run uses fixed two-prompt batches without labels, padding only on the right. It stores no example strings publicly. Check the first-action agreement between these independent passes and ordinary free generation, which uses length-sorted batches with left padding. Report residuals and ties. Report paired means and 10,000 within-pair percentile resamples with PCG64(1200394) for the difference of blank minus intact loss. Average the languages within each pair. Use the existing GPU and memory bounds. No new model selection is permitted.
