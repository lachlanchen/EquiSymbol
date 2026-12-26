# When can the visual index forget its probabilities?

[Design](protocol.md) · [Lean source](../../../research/formal/PageSearch.lean) · [Kernel record](proof.json)

### What the eight bytes represent

Each patch of a page keeps sixteen choices among sixteen symbols each. Within a group a choice is the centre of a regular simplex, $e_k-\mathbf{1}/16$, whose distinct vertices are $\sqrt 2$ apart. The question remains a distribution $x$. Its inner product with the chosen centre is $x_k-1/16$. Adding back the constant makes scores easy to calculate. Permuting symbols independently within groups leaves every score unchanged when the stored addresses follow the permutation. This includes ties provided we transport the existing winner. Repeating argmax after a permutation with a new tie order can assign another vertex. The full page uses $x\cdot p$ in place of $x_k$, with $p$ the distribution before discarding probabilities.

If $x_g$ are the sixteen question distributions, average the sixteen scores before taking a maximum over the page. All groups describe **the same patch**. Then add the best scores of all question patches. Different question patches can select the same page patch. This rule maximises the sum over all assignments, each of which we call a path. It does not enforce a reading order.

### A sufficient test with only two paths

Consider every linear mixture between the full and compressed patch scores. For an assignment with endpoint totals $a,b$, its mixture total is $(1-t)a+tb$ with $0\le t\le1$. The best assignment can change. Even two correct endpoint rankings can hide a reversal. One page has assignments with totals $(4,0)$ and $(0,4)$. A competing page with a single $(3,3)$ loses at the endpoints and wins halfway.

Suppose one page wins both endpoints strictly, with scores $D,H$. Let $d,h$ be the best scores over the other pages at the two endpoints. Every competing assignment lies below or on the chord from $d$ to $h$. Let $u$ be the compressed score of the winner's full assignment, and $v$ the full score of its compressed assignment. If these were the only two assignments available on that page, would they suffice to beat the entire competing chord? Write
$$
 A=D-d,\qquad B=H-h,\qquad C=\max(h-u,0),\qquad E=\max(d-v,0).
$$
The answer is yes precisely when
$$
 AB>CE.
$$
The two lower bounds on the margins are $(1-t)A-tC$ and $tB-(1-t)E$. The first is positive to the left of $A/(A+C)$, the second to the right of $E/(B+E)$. At least one is positive throughout exactly under the displayed inequality. Clamping the cross deficits to zero could matter at endpoints, which already have their own strict winners. Equality permits a tie. A failed certificate allows other assignments to rescue the same page, or the true rival to fall below the chord. Failure does not imply an actual change of rank.

The [eight checked statements](proof.json) include the path calculation, the strict condition on the two witnesses and its lifting to all the competitors. A tie among paths of one page is harmless. A tie among pages is resolved by source order and never counted as certified.

### Numerical contract

The displayed addresses, selection and proof all operate on observed scores. At inference use float32 projections without TF32, then round the individual patch scores to multiples of $2^{-24}$ before taking maxima. Ties choose the first patch and the first page. The total for a page is the sum of the resulting signed integers. Division by the common number of question patches and grid scale is unnecessary for ranking. This convention makes a bit-exact integer witness possible. Evaluate $AB-CE$ with arbitrary precision integers. The certificate covers all mixtures **after** this rounding. It makes no claim about other encoder implementations, about hardening the inputs of an earlier layer, or about retrieving the correct page. The optimiser uses real-valued scores at float32 precision without rounding and a straight-through derivative for each stored symbol.
