# Which region changes when the reader sees a question?

[Lean statements and proofs](../../../research/formal/ReadingField.lean) · [Kernel report](proof.json)

A dark heading can attract the eye whether a reader is looking for the date or the price. Suppose the influence of the heading is unknown and can vary freely from page to page. What information about the question is still identifiable?

## One observation is insufficient

For one attention head write $a_i$ for the logit of image position $i$ at the end of the picture and $b_i$ for its logit at the end of the request. The same causal pass supplies both rows. Let $s_i$ be an arbitrary preference for that position and $u,v$ be arbitrary row offsets. The score transformation is

$$
(a_i,b_i)\mapsto(a_i+s_i+u,\ b_i+s_i+v).
$$

A reader of just one row that ignores every such preference is necessarily constant. For any desired row choose the difference as the nuisance. Two rows admit a **maximal invariant**. Retain the changes $d_i=b_i-a_i$ up to a common additive constant. For any pivot $j$, two inputs have identical $d_i-d_j$ for every $i$ if and only if one is obtained from the other by the transformation above. To construct it set $s_i=a'_i-a_i$, $u=0$ and $v=d'_j-d_j$. This equivalence characterises all distinctions available to an invariant function of these observations.

The same identity arises in an equilibrium model with competing sites. If the occupancies are proportional to exponentials of negative dimensionless energies, the ratio of the two odds is

$$
\frac{P_b(i)P_a(j)}{P_a(i)P_b(j)}
 =\exp(d_i-d_j).
$$

Both partition functions cancel, including the mass of other sites. This is why a reader can work on individual logits before forming an attention map. The physical motivation is the [statistical weights of competing bound states](https://doi.org/10.1073/pnas.1015616108). Here the logits are model outputs. No physical energy is measured.

## From scores to a region of the original image

At each head $h$, compare the response to its surroundings. With a nonnegative kernel $K$ whose rows sum to one, mix the features using learned signed coefficients

$$
F_i=\sum_h\left[w_h d_{hi}+v_h\sum_j K_{ij}(d_{hi}-d_{hj})\right].
$$

This local comparison is motivated by [centre and surround in retinal receptive fields](https://www.cns.nyu.edu/~david/courses/perception/lecturenotes/ganglion/ganglion.html). The coefficients are fitted to pages. They can also suppress edges. Under the preceding nuisance transformation, the local contrasts are unchanged and $F$ changes only by a constant.

A crop is chosen by its total weight $M(R)=\sum_{i\in R}\exp F_i$. A single position is a possible region. If the changes at each head have errors bounded by $\epsilon_h$, then every field value has error bounded by

$$
B=\sum_h(|w_h|+2|v_h|)\epsilon_h.
$$

Each positive summand of $M$ is multiplied by a factor between $\exp(-B)$ and $\exp(B)$. Thus if the best region outweighs the runner-up by a factor strictly greater than $\exp(2B)$, the same region wins. This statement also holds for overlapping windows and arbitrary joint errors. It requires the same index set, geometry and admissible regions. It says nothing about cases where a changed picture moves the cuts. The theorem applies to real arithmetic. A numerical implementation must include its errors in the bound before claiming an exact certificate.

## Limits and related work

A spatial preference can be useful. The bottom of a receipt often contains the total. Removing a preference can lose information. The two observations have different positions in the prompt and the question can affect the document in ways that are not additive. The proof does not make attention a causal explanation of a generated answer.

[ViCrop](https://arxiv.org/abs/2502.17422) already uses relative attention for close reading. [Doc-AGround](https://aclanthology.org/2026.findings-acl.16/) learns to weight attention heads for document grounding. The question here is whether two positions of the **same causal prompt**, the restriction imposed by the maximal invariant, and local contrast together help a reader return evidence and answer a question. Separate comparisons are needed for each claim. A favourable crop or representation alone cannot settle it.
