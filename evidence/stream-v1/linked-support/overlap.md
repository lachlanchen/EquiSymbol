# How frequent would the same matches be after a shuffle?

A single shared name can produce many matching fragments. Positions overlap, letters recur and the two streams have different lengths. We wanted a measure of overlap that could be computed directly on the marks with all three effects present.

## Conditional comparison

Hold the page, length $k$ and multiset of question glyphs fixed. Assign the $m$ indexed question glyphs uniformly to the $m$ slots. At a fixed question start and for a fixed run $v$ on the page, let $a_g$ count glyph $g$ in the question and $b_g$ count it in $v$. Among the $(m)_k$ ordered selections of distinct indices, the favorable ones assign distinct copies of each glyph to its required slots. Thus

$$
p(v)=\frac{\prod_g(a_g)_{b_g}}{(m)_k},\qquad (a)_b=a(a-1)\cdots(a-b+1).
$$

Take $(a)_0=1$ and $(a)_b=0$ for $b>a$. Counting indexed copies handles repeated letters and spaces. An observed match to a rare ordered group carries more weight than a match to a common one. A page run that needs more copies than exist makes no contribution.

Write $I$ for the set of pairs consisting of one page start and one question start. Compute

$$
S=\sum_{i\in I} w_i\frac{1\{\text{the two windows at }i\text{ agree}\}}{p(v_i)}.
$$

For each feasible pair the expectation of the ratio is one. Assign zero to the entire ratio for an infeasible pair. Thus $E(S)$ is **exactly the weight on feasible pairs**, even when windows share many of their marks. For fixed nonnegative weights of sum at most one and $t>0$, $\Pr(S\geq t)\leq 1/t$. If no windows fit, $S=0$. Our implementation uses equal weights, groups identical runs before summing and feeds $\log(1+S)$ and the separate fraction of covered question starts to a logistic fit.

The null model concerns a permutation of question marks. It assigns no probabilities to the truth of a response. The bound applies at a fixed length and with weights fixed before the permutation. Neither the fitted combination of features nor a length selected after seeing a match automatically inherits the bound.

## Cost of the decision

Let $p$ be the true conditional probability of a correct, correctly located answer. The expected utility of accepting is $4p-3$, and checking earns zero. Thus acceptance is strictly preferable above $3/4$. Suppose an estimate $q$ has $|q-p|\leq d$. If the decision at $q$ is wrong, $3/4$ lies between $q$ and $p$, so the cost relative to the best action at $p$ is at most $4d$. Errors in estimates near the threshold matter most for choosing the action. No pointwise guarantee on the fitted estimate is assumed.

## Verification

[ReadingSupport.lean](../../../research/formal/ReadingSupport.lean) verifies the finite-event expectation, weighted total, nonnegativity, upper tail, threshold and regret bound for supplied event probabilities. The counting argument above identifies those probabilities in the glyph model. [The kernel receipt](kernel.json) covers seven declarations in Lean 4.12. The [software checks](../../../tests/test_linked_support.py) enumerate small permutations and compare the grouped calculation. The distinction matters because a proof for the abstract feature does not by itself certify the camera, the implementation or the learned probabilities.
