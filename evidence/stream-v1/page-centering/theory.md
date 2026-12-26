# When background compression preserves the page

[Eight Lean results](../../../research/formal/PageCentering.lean) · [Kernel record](proof.json) · [Index code](../../../equisymbol/visual_dialogue/page_centering.py) · [Comparison design](protocol.md)

For one observed patch with soft code $q$ and a page patch with addresses $a$, write
$$
f(q,a)=\frac{1}{16}\sum_{g=1}^{16}q_{g,a_g}.
$$
The page score for one patch is the maximum over all its addresses. Average this maximum over the patches of the incoming question to obtain $S$. The background $B$ is the same average over reference patches sampled from fitting questions. The adjusted score is $S-\lambda B$. A page keeps exactly the same optimal patch path for every value of $\lambda$. If the page changes, the highlighted path must be recomputed on the new winner.

## Why averaging can be wrong

Suppose two reference patches point to different marks on a page. Each may find a perfect match. Their mean may find only half a match. For a cluster with positions $i$, let $a_i$ maximise the score of position $i$ and let $c$ maximise the score of the mean. The uncompressed total minus the compressed total is exactly
$$
\sum_i \big(f(q_i,a_i)-f(q_i,c)\big)\ \geq\ 0 .
$$
Linearity at a fixed address gives the identity. Equality holds precisely when the common patch $c$ is optimal for every member, allowing ties. The argument works cluster by cluster with no independence assumptions. It concerns exact arithmetic. In the executable test, the reference means are stored at float32 and patch scores are rounded to a multiple of $2^{-24}$. We measure the signed residuals at the actual lattice precision. The small tolerance on negative deviations is an engineering check.

## A certificate from the spread

Use the same weights on each page, including the total multiplicity of its reference patches. For a fixed question style, let $C_j$ and $R_j$ denote the adjusted scores using the centroids and all sampled patches respectively on page $j$. Put $e_j=C_j-R_j$. If $i$ wins with centroids, its smallest margin over a rival under the full bank is at least
$$
\min_{j\ne i}(C_i-C_j)-(\max_j e_j-\min_j e_j).
$$
The ranking difference contains only the *difference* of the two page errors. A common offset of any size cancels. A strictly positive bound ensures a unique winner. Equality may hide a tie. The code checks this on signed integers after clearing denominators, without assuming the sign of any rounded residual. The check uses an audit with the full sampled bank. Ordinary queries use only the compressed offsets. Neither a certificate nor a tie establishes that the page is the right one.

## What kind of error can centring cancel?

A constant attached only to a question cancels in all page comparisons. If an arbitrary additive attraction of a page occurs equally in both its score and the reference bank, unit subtraction is the unique scalar choice removing it identically. Other coefficients leave a fraction $1-\lambda$ of that particular nuisance. They may nevertheless perform better when the background itself contains useful information. We choose this amount on fitting pages and compare it with unit subtraction and with the unchanged index. The proof does not imply that image similarity actually follows an additive model.
