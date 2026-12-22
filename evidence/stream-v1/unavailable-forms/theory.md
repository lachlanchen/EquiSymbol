# A missing form competes with a drawing

[Lean source](../../../research/formal/UnavailableForms.lean) · [Kernel report](proof.json) · [Study](protocol.md) · [Additional comparison](pooled.md)

On a page with four possible captions, suppose the reader assigns 40% probability to one pictured form and 20% to each of three missing forms. The picture is the most likely single form. Declining would be right 60% of the time.

## What is the best reply?

Condition on a correctly opened page and the observed question. Let $p_i$ denote the conditional probability of requesting caption $i$. Assume a finite set of distinct captions, a unique visible reply for each represented caption, and one shared answer for all missing captions, “unavailable in this edition”. Let $M$ be the missing set. For a page with at least one visible form put

$$x = \max_{i\notin M}p_i,\qquad y = \sum_{i\in M}p_i.$$

Give each correct response one point. The best expected credit is $\max(x,y)$. The visual reader can compute this decision from **unnormalised** weights on the same scale. Keep a highest scoring picture when its weight strictly exceeds the total missing weight. Otherwise decline. If all captions are missing, decline. If none is missing, a highest scoring picture wins for any probability distribution. These results follow from summing the probabilities of caption events that share an answer (`missing_mass`, `picture_mass`, `no_pictures`, `pooled_value`, `optimal`).

## The cost of comparing single alternatives

Suppose $k=|M|\ge 1$ and $u=\max_{i\in M}p_i$. A second rule keeps a picture when $x>u$. Pooling the missing alternatives can only remove answers (`no_added_attribution`). The gain in expected credit is zero except when $u<x<y$. In that case it is $y-x$. Since $y\le ku$ and $x+y\le 1$,

$$(k+1)(y-x)=(k-1)(x+y)+2(y-kx)\le k-1.$$

Thus the largest possible loss from comparing single alternatives has supremum $(k-1)/(k+1)$ (`gap_bound`, `regret`). The bound is sharp without any tie in the top caption. Give each missing caption mass $(1-d)/(k+1)$, with $d>0$ arbitrarily small, and give one present caption that same mass plus $d$ (`sharp`). The construction accounts for the entire unit mass.

## What if the scores are wrong?

Let $q$ be the estimated distribution used by the reader. For a fixed action, expected exact credit is a sum over a subset of requested captions. For a pair of actions the difference has a coefficient in $\{-1,0,1\}$ at each caption. Its change from $p$ to $q$ is at most $\sum_i |p_i-q_i|$. The selected action maximises credit under $q$. Consequently its regret under $p$ is no larger than that same bound, twice total variation for probability distributions (`step_bound`, `misspecified`).

The theorem concerns per-request accuracy. The study also gives equal weight to entries with and without the requested drawing, where class frequencies differ. It measures calibration, mistakes in opening a page and the effects of damaged type separately. A model can make the right decision about the wrong page. No decision about an absent item establishes that its historical form never existed.
