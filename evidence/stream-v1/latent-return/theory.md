# Which prediction should replace the missing ink?

[Protocol](protocol.md) · [Lean source](../../../research/formal/LatentReturn.lean) · [Kernel check](proof.json)

A person asked about a street sign may expect a name before resolving all the strokes. Here the predictor has to anticipate **where an answer will be legible**. A second reader on the training photographs can see the answer in print. It provides a distribution over possible locations. Averaging the log scores of the possible teachers and predicting what one would see on average can lead to opposite decisions.

## The quantity to predict

Fix a photo and an image of a question. Write $b$ for the privileged observation in training and $w_b$ for its conditional probability. Think of repeated annotation or incomplete knowledge of the reader's state. The observation can include the answer strip and annotated region. Let $a_b(i)$ be the teaching probability at site $i$. These sites are visual addresses, including competing boxes for the same lettering. Discard padded sites and empty cells. Let $c(i)$ be the cell containing $i$. Write $p_b(c)=\sum_{i:c(i)=c}a_b(i)$. All distributions are finite, with strictly positive teacher and student probabilities on the retained support. Zero mixture weights are allowed.

The current optical reader gives $r_i=P(i\mid c(i),\text{photo, question})$, normalized within each cell. Preserve that fine reading. A new forecast $u$ assigns the site probability $L(u)_i=u_{c(i)}r_i$. This also describes a change in energy by a common offset within a cell. The ratios for two sites in that cell cannot change. The total mass and conditional statements are exact (`lift_unit`, `preserve`).

Let $m=\sum_b w_b p_b$. Then

$$
\sum_b w_b\{D(a_b\Vert L(u))-D(a_b\Vert L(m))\}=D(m\Vert u)\geq 0.
$$

The proof cancels the fine reading, groups the log ratio by cell and exchanges the finite sums (`forward_regret`, `forward_optimal`). This gives a training objective in 256 numbers even when the original field has 6,400. The reduction concerns the predicted distribution. It does not reduce the cost of producing the original observations. For reverse divergence **on the cell distributions**, let

$$
g_c=\exp\bigg(\sum_b w_b\log p_b(c)\bigg),\qquad G=g/\sum_c g_c.
$$

The mean reverse loss at $u$ exceeds its value at $G$ by $D(u\Vert G)$ (`reverse_regret`, `reverse_optimal`). This result depends on where the divergence is taken. Reversing the full site divergence before grouping could also penalize mismatches in the local distributions.

## A testable difference and a limitation

Three parts of $(.75,.25)$ and one part of $(.01,.99)$ give mean $(.565,.435)$. The geometric ordering reverses because $.75^3\, .01 < .25^3\, .99$ (`strictly_different`). The objectives can therefore select different glyph regions even with perfect fitting. An individual training record contains one actual observation. The identities concern a conditional population. They make no claim about the ordering learned by finite networks or the chance of meeting a particular overlap threshold.

In exact arithmetic the best site among one within-cell maximum per cell attains the global maximum (`maximum_test`). This lets a reader show the original pixels from a selected address. Yet even a perfect coarse predictor is powerless if no representative carries a good box. We will count examples where there is no good proposal, where a good proposal is lost within its cell, and where a good representative exists but the global decision misses it. This post hoc decomposition uses reference boxes only for analysis.
