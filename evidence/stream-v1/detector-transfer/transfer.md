# When can a change in evidence reverse a decision?

[Design](protocol.md) · [Lean](../../../research/formal/DetectorTransfer.lean) · [Kernel check](proof.json)

Suppose the brightest location has been correctly found. A second reader sees six probabilities at that place, one for each field and one for other print. If the detector has already seen this photograph, its preferred field could be much clearer than it will be at deployment. One can measure that change before training the second reader.

For probability vectors $p,q$ on a finite alphabet write $D(p,q)=\sum_i(p_i-q_i)^2$. If $i$ leads $j$ under $p$, but $j$ ties or beats $i$ under $q$, then

$$
(p_i-p_j)^2 \leq 2D(p,q).
$$

Indeed the displacement of their difference is at most $\sqrt{2D}$ by projecting onto $e_i-e_j$. The factor two is sharp, as a change from $(1,0)$ to $(1/2,1/2)$ shows. A margin whose square exceeds twice the drift protects the current winner against **every** other symbol. The winner can still be wrong. If $p$ is the true conditional law, $D$ is also the excess expected loss of predicting $q$ under the unscaled multiclass Brier score, so the same bound controls squared conditional regret. In the measurements the trained detector has no such guarantee.

For measured evidence, use the observed one-hot $y$, the seen prediction $u$ and the omitted prediction $v$ at exactly the same annotated point. Expand the squares without setting a random error to zero.

$$
D(y,v)-D(y,u)=D(u,v)+2\langle u-y,v-u\rangle.
$$

The first term measures how far the probabilities moved. The second distinguishes reinforcing a pre-existing error from correcting it. Both terms are computable even when every image is different and the two fits share training examples. We report sums and means on training positions, including distractor numbers, which have their own class. Use the annotated cell at the same resolution as detector training. Use each valid geometry once per occurrence. Report top-one agreement, strict margins that meet the sufficient bound and numerical residuals, separately for the five fields together and for other print. These observations do not enter deployment. A field reader at test time still has to locate the ink.

The comparison is related to [training on cross-validated predictions](https://link.springer.com/article/10.1023/A:1018046112532). There are two reasons why even a large observed shift might have little effect. The second reader already sees the pixels and the training procedure sometimes masks the detector's role scores. Also, a detector trained on three folds can make different mistakes from a detector trained on all four. The comparison between the two second-stage fits tests the practical effect directly.
