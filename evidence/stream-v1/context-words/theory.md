# Does the predictor distinguish the covered sites?

[Training comparison](protocol.md) · [Visual objective](../../../research/context_words/learning.py) · [Proof](../../../research/formal/StreamMaskedWords.lean) · [Kernel record](theory.json)

Fix the question, visible marks, mask and predictor. At the active covered positions $i$, let $x_i$ be the predicted directions and $y_i$ the language instructor's target directions, after normalization. Write $L(x,y)=\sum_i (1-x_i^\top y_i)$. A permutation $\pi$ moves the targets while preserving the mask and every vector. The cyclic control sends each target to a different site.

**Any predictor producing one vector for the whole page has exactly the same loss under both assignments.** This holds even when the mean target is nonzero. Subtracting the common context before normalization need not leave a zero mean after normalization. For any fixed vector $z$, the gap satisfies

$$
G=L(x,y_\pi)-L(x,y)
=\sum_i (x_i-z)^\top(y_i-y_{\pi(i)}).
$$

The [formal bound](../../../research/formal/StreamMaskedWords.lean) gives
$G^2\le V D$, where $V=\sum_i\|x_i-z\|^2$ and $D=\sum_i\|y_i-y_{\pi(i)}\|^2$. Choose $z$ to be the mean prediction. When $D>0$, a nonzero measured gap certifies at least $G^2/D$ variation among the predicted vectors on this request. If every target direction is the same, the comparison cannot discriminate any predictor. If all predictions coincide, the gap is zero. The implemented average divides the summed gap by the number of active sites for each request.

This is a within-model statement. Comparing raw losses of two separately fitted models does not give this certificate. A varying prediction can also encode position alone. The downstream comparison therefore requires improvements over both cyclic supervision and direct training on real questions, with the hidden-word head removed.
