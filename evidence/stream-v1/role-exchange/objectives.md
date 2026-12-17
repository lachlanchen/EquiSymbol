# How much can the other placements hide?

[Model comparison](protocol.md) · [Training code](../../../research/role_exchange/learn.py) · [Training index check](objectives.json) · [Nine Lean statements](../../../research/formal/QuestionCoverage.lean) · [Kernel receipt](axioms.json)

Each article supplies two questions and four versions of the page. Let $s_{qj}$ be the set of correct, distinct **locations** for question $q$ on version $j$. For a normalized law $p_{qj}$ over locations, the cost is

$$\ell_{qj}=-\log\sum_{i\in s_{qj}}p_{qj}(i).$$

Logarithms are natural and costs are in nats. The [training index](course.md) contains 45,842 articles. An independent traversal of the start and length codes found 480,762 accepted locations over 366,736 responses. Each of the 183,368 pairs has two disjoint sets. Several occurrences can represent the same answer.

### The page cannot select the question

Suppose a reader assigns the **same** location law to two questions on a particular version. The two correct masses $x,y$ then sum to at most one. Their product is at most one quarter, so the mean answer cost is at least $\log 2$. The paired assignment margin cancels exactly and adds $0.25\log 2$ to the objective before corpus weighting. One equal split over the two disjoint sets attains this bound for these terms. The production loss gives 0.866434 nats in the two-location example. Even a best possible fixed location can be correct for at most one of the two questions.

An input with the question erased can still reveal its width and change grouping. The bound applies to identical predictions after alignment to page coordinates. It does not assume all erased predictions coincide.

### One hard placement matters

The Coupled loss for a single question, before the paired penalty or feature transfer, is

$$C(\ell)=\tfrac18\sum_{j=1}^4 \ell_j + \tfrac12\max_j\ell_j
=\max_{w_j\ge1/8,\ \sum w_j=1}\sum_j w_j\ell_j.$$

To see equality, give every placement weight $1/8$ and put all remaining weight on a maximizer. The converse follows by bounding the contribution of any excess weight by the maximum. The loss keeps at least half the emphasis of ordinary averaging on every version. A unique hardest version receives $5/8$ rather than $1/4$ of the gradient. At ties the implementation divides the excess equally. The numerical check includes ties on all four placements and compares all derivatives against the maximizing weights.

A wrong location that ties or beats every one of $k$ acceptable locations has probability at least $1/k$ of their combined mass. The combined mass is then at most $k/(k+1)$. Failure therefore costs at least $\log(1+1/k)$. Take $K$ to be the largest alternative count in an article. For the two equally weighted questions,

$$\tfrac12(C(\ell_1)+C(\ell_2)) < \tfrac5{16}\log(1+1/K)$$

suffices to exclude every wrong modal location, ties included. The corresponding sufficient bound for the ordinary mean over eight requests has coefficient $1/8$. Concentrating the cost in one layout of one question attains the ratio between these coefficients. The objectives themselves have different values. The inequality gives a test on a **single training article**, without implying better generalization.

For 33,456 articles with one valid location per question and placement, the two thresholds are 0.21661 and 0.08664 nats. For the two articles with $K=49$ the thresholds fall to 0.00631 and 0.00253. Neither a training mean across articles nor a comparison against a single alternative establishes the eight decisions.

To reproduce the index and gradient checks with the private training index, run `python -m research.role_exchange.objectives`. The public theorem check uses `python -m research.check_stream_theory QuestionCoverage` and the existing project mathlib installation. The proofs cover the algebra over real probabilities. The empirical comparison uses trained networks and finite precision.
