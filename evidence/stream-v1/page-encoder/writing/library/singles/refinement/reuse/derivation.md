# Which source positions matter for compression?

The first-position head assigns a score to each visible cell. Given query $h$ and page keys $x_1,\ldots,x_n$, the original score is proportional to $h^\top B x_i$. A second writer learned $A$ from training programs in which even a one-character name can be a quotation. We want to retain the **choices** of the second writer without storing both full sets of position weights.

## Remove the constant before reducing rank

Write $\bar x$ for the mean of eligible keys on this page. Subtracting $h^\top A\bar x$ from every score changes neither the maximum with its tie rule nor the softmax probabilities. This holds separately for any approximation. Thus the relevant position error uses $x_i-\bar x$. A one-cell page contributes zero key variation. Centering the queries would not have this property.

For each training drawing that passes the second gate and has eligible cells, give its query one vote and split a second vote evenly across its eligible keys. Write $H$ for the uncentered query second moment and $X$ for this page-centered key second moment, both averaged over eligible decisions. Replace either matrix $C$ with $C+10^{-5}\operatorname{tr}(C)I/\dim(C)$. The two regularizers are fixed before scoring.

Consider independent random vectors $u,v$ with these regularized second moments and put $P=H^{1/2}$, $Q=X^{1/2}$ for the symmetric roots after regularization. A projection $R$ of rank at most four is to approximate $D=A$ for replacement, or $D=A-B$ when sharing the original pointer. With $E=D-R$,

$$
\mathbb E (u^\top E v)^2
= \operatorname{tr}(E^\top H E X)
= \|P E Q\|_F^2 .
$$

The first equality follows by conditioning on $u$ and taking $\mathbb E vv^\top=X$. The second follows by cyclic invariance of trace. Both multipliers are invertible when the two raw traces are positive. Multiplication by them preserves rank. The best unconstrained rank-four approximation to $P D Q$ in squared Frobenius norm keeps its four leading singular components. To see the lower bound, project the columns of $P D Q$ onto the column space of any competitor. This can only decrease the error. A projection of rank at most four captures at most the sum of the four largest squared singular values, since its diagonal in the left singular basis lies in $[0,1]$ and sums to at most four. The truncated decomposition attains the bound. Undoing the multipliers gives

$$R_\star=P^{-1}[P D Q]_4 Q^{-1}.$$

The [implementation](../../../../../../../../radial/ilm/pointer_update.py) splits the square roots of the retained singular values between factors. The [independent check](../../../../../../../../research/check_ilm_pointer_fit.py) uses Cholesky coordinates. They can differ by orthogonal transformations, so it compares the product and the actual discarded squared norm. Rotating multiple tied singular vectors across the truncation boundary could change the optimal matrix. The check also reports the boundary gap.

## What the derivation leaves out

Real queries come from particular pages. Independent draws from the two marginals ignore that dependence. They also give a small error at an obvious winner the same weight as a small error at a near tie. For one query, let the full winner exceed every other address by more than twice the maximum absolute error in centered scores. Its address is then unchanged, by subtracting the worst two errors. The training average alone gives no such uniform bound. The [visible-image condition](../inference/invariance.md) can be weaker still when several addresses show the same glyph.

The [distillation comparison](../../../../../../../../research/train_ilm_pointer.py) uses actual page–query pairs and trains only the two correction factors against the full distribution over eligible positions. If $p$ is the full distribution and $q$ the corrected softmax at temperature $T$, differentiation of $\sum_i p_i(\log p_i-\log q_i)$ with respect to unscaled student logit $z_j$ gives $(q_j-p_j)/T$. Ineligible cells and pages without a decision have zero gradient. No additional teacher is needed for inference.

## Relationship to earlier methods

[ASVD](https://arxiv.org/abs/2312.05821) uses activation statistics for low-rank compression. [SVD-LLM](https://arxiv.org/abs/2403.07378) studies whitening before truncation. [LoRA](https://arxiv.org/abs/2106.09685) trains small factors alongside frozen weights. The experiment here asks a narrower question about a bilinear visual pointer. It centers the candidate cells within each page, weights both sides of the position operator, and checks the preserved draft, physical pictures, cited source and name separately. The derivation concerns the surrogate above. It gives no accuracy guarantee for a new illustrated question.
