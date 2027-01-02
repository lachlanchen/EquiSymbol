# When a list of labels loses the answer

Two questions on an illustrated page can require opposite decisions. One asks for the date printed under a sign. The other asks for the sign at that date. Ranking the drawings can identify the relevant drawing while discarding the information needed to decide whether to return it.

[Design](protocol.md) · [Model](method.md) · [Lean source](../../../research/formal/MixedQuotes.lean) · [Kernel audit](kernel.json)

## The missing offset

Let $x_i$ be the score assigned to drawing $i$. Given two drawings, their odds are $\exp(x_i-x_j)$. Adding a constant to every score leaves every such comparison unchanged. Even a complete list of these comparisons fails to distinguish two situations in which all the scores have the same ordering but opposite signs.

We give the ordinary writer a place in the same decision, with fixed score zero. It can quote an ordinary word, decline or itself write an unlabelled mark using a temporary address. The distribution on *actions* is

$$
Z=1+\sum_i\exp x_i,\quad P(W)=1/Z,\quad P(i)=\exp(x_i)/Z .
$$

Every individual score can now be recovered as $\log(P(i)/P(W))$. If the highest score crosses zero, the decision can change without any change to the relative odds between drawings. With no drawings the writer receives probability one. The [same camera and writer](observation.md) supply both kinds of answer.

## What a decision without the question can do

Suppose one page needs the writer for the first request and a particular pointer for the second. Any decision distribution that ignores the question assigns the same probabilities in both cases. The two correct actions are disjoint. Their probabilities $p,q$ satisfy $p+q\leq1$, so

$$
4pq\leq1,\qquad -\log p-\log q\geq\log 4 .
$$

The log inequality assumes positive probabilities. One drawing at score zero attains the bound. Averaged over the two requests, even a perfectly calibrated question-blind choice costs at least **one bit per decision**. A deterministic question-blind choice cannot choose both required actions.

This is a limit on learning the designated action labels. It imposes no one-bit lower bound on the final answer. For instance, if the ordinary writer returns the correct drawing with conditional probability $r$, that drawing can obtain $q+pr$ from the two paths. We therefore assess final answers by checking the actual glyphs and source intervals. We measure agreement with the training action separately.

The [twelve formal results](kernel.json) concern real numbers and finite candidate sets. They establish these identities and inequalities independently of any quality measurement. They assume neither accurate optical recognition nor exact floating-point computation.
