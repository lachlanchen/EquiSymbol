# What a rotation within each glyph controls

Let $y_i$ be the visual identity of a training site. Keep all data, the current model and the sampled occlusions fixed. Let $s_i$ be the unit student feature produced from the visible line and $t_i$ the unit reference feature from a separately presented unobscured line. Gaps receive no auxiliary weight. Use the nonnegative weights $w_i$ of the objective, including its distinct normalizations for visible and hidden sites. Sites not in the current batch receive weight zero.

Define $G_g = \{i:y_i=g\}$ and $\bar t_g = |G_g|^{-1}\sum_{i\in G_g}t_i$. Choose a uniform cyclic shift on each group, including the zero shift, assigning occurrence $i$ to $\pi(i)$. For every $i$, each member of its group occurs exactly once among the possible shifts. Hence $\mathbb E t_{\pi(i)}=\bar t_{y_i}$ even for a singleton. Each realized shift preserves the group's target multiset exactly over a pass. No independence of sites within a group is needed.

The cosine loss on an assignment is $L(\pi)=\sum_i w_i(1-s_i^\top t_{\pi(i)})$. By linearity,

$$
\mathbb E L(\pi)-L(\mathrm{id})
=\sum_i w_i\, s_i^\top(t_i-\bar t_{y_i}).
$$

For equal weights within a group, its contribution is the sum of inner products of centred student and teacher features times the common weight. For unequal weights the uncentred expression above remains exact. A teacher feature that depends only on the character makes the difference identically zero. A model scoring well solely by predicting the right canonical picture cannot obtain a systematic alignment advantage from that feature alone.

The expected number of fixed addresses per pass is one per nonempty group. A repeated sentence, similar neighbours or equal features can survive a changed address. The control breaks consistent occurrence matching in expectation over shifts. It does not erase every linguistic relationship. The identity concerns a fixed model and weights independent of the sampled shift. Training trajectories later depend on previously sampled assignments, and a single realized training comparison need not equal this expectation.

## Why hide the position?

Visible ink can explain much of the teacher's variation. On covered positions only the remaining line and the position at which the feature is measured are available. The prediction can use spacing, local typography and neighbours. The learning objective combines the two types of sites. It cannot by itself attribute a gain to the covered ones, or distinguish lexical meaning from visual context. The downstream outcome in the [protocol](protocol.md) is exact subject selection from an image.
