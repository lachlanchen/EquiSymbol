# Learning a set of visible addresses in fourteen coordinates per mark

Some printed answers occupy multiple distant positions. Selecting a continuous window includes unrelated material. A local foreground threshold has another limitation. The value of including a mark depends on the number of marks that belong to the answer, which need not be independent of its location. We consider one visible cell per address. Even identical drawings at different positions are distinct. The ordered output consists of the selected original cells in page order.

## Question and scope

Can a reader predict a compact representation of the answer mask and use it to select the number and location of returned glyphs? The target for this analysis is Dice overlap on addresses, twice the size of the intersection divided by the sum of the sizes. It differs from resemblance of words or agreement in meaning. Use nonempty reference sets and actions with between one and 8,192 possible marks. Handle a missing observation as a system error in the application. If an empty answer is allowed and rewarded, it needs its own probability and comparison.

[Waegeman and colleagues](https://www.jmlr.org/papers/v15/waegeman14a.html) study optimal prediction of F-measure. [Zhang, Ramaswamy and Agarwal](https://proceedings.mlr.press/v119/zhang20w.html) give quadratic-dimensional convex calibrated surrogates. [Zhang's lower bound](https://arxiv.org/abs/2608.08399) concerns exact calibration. [RankSEG](https://www.jmlr.org/papers/v24/22-0712.html) studies Dice-optimal segmentation. The underlying reciprocal-sum approximation is related to [Moussa's separation of the Cauchy kernel](https://arxiv.org/abs/1909.06911). We seek an explicit uniform **approximation**, with a separate bound for searching fewer output lengths. Neither the use of ranking nor separation of that kernel is new.

## Representation

Use the powers of two 1 through 8,192 in descending order. At pivot a, define

    phi_a(m) = 2 sqrt(a) / (m+a) product_{b before a} (m-b)/(m+b).
    T(A) at position i = phi(|A|) if i belongs to A, else 0.

Predict the conditional mean of T. Score a proposed mask by its inner product with the prediction. At fixed length k, rank the sitewise products with phi(k), keep the top k and sum. Break ties in reading order, then by shorter length. Use a grid starting at 1 and ending at the available length n. After l choose the smaller of n and max(l+1, floor(33l/32)). Compare both full and reduced searches on the very same moments.

Show that the product correction for the dot product telescopes, the target norm is at most one and the worst relative error for nonzero overlaps is at most 1/1089. Establish the separate decision loss from rounding length. For an optimal size k strictly between consecutive grid values l and u, compare keeping the best l of those marks or extending them to u. The comparison must hold for arbitrary co-occurrence and mixtures of reference sizes, including disjoint support. Show why a small squared error in predicting the field suffices and where it stops being informative. Certify the bound in Lean 4. A bound for an ideal conditional mean does not certify an estimated network.

## Numerical checks

* Compare all 8,192 squared pairs of positive lengths to the exact kernel in blocks on CPU. Include both endpoint orders, exact powers, the worst pair, the norm and the grid endpoints. Verify the dyadic residual and every integer gap. Test every nonempty binary subset against the direct rule on small populations with repeated and mutually exclusive answers.
* Use a fixed population diagnostic on the first 64 eligible [DuReader-vis](../document-eye/protocol.md) training documents in publisher order with 512 to 8,192 annotated marks and a nonempty answer. This is a test with known distributions. It has no access to the development photographs or answers. Associate each ground-truth mask with a mixture of transformations at the same page width. Include the true mask, a contiguous subset, overlapping shifted answers, an additional disjoint run and a page-length distractor. Use the same realized discrete distribution in all computations, record it by hash and solve the full exact decision from that distribution. It is an artificial uncertainty test on real geometry. Report worst and median regret, ties, change of optimum, time and workspace separately for the exact law, full compact search and grid search. Report storage for the dense table separately from streaming and sparse alternatives. Do not infer practical speedup over every alternative. Validate all measured losses including approximation against the deterministic bounds. A later reading experiment must separately assess whether the learned answers improve.
* One CPU core, 11 GiB, zero swap, up to two hours per stage. Keep all provenance and aggregate measurements. No answer wording leaves the private area.
