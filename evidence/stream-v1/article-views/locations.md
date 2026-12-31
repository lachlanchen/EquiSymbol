# Which part of the page contains the answer?

A camera captures overlapping strips of a page. A mark near a cut may appear in two strips, but [one strip owns its position](../../../research/formal/WindowReading.lean). Every legal quotation therefore has one address $(v,s)$, where $v$ is a view and $s$ is an interval whose first mark it owns. Identical text in two paragraphs has two addresses.

Write $b_v$ for the model probability of the owning view. It is a softmax of a learned score plus the logarithm of the fraction of starts owned by the view. Let $r_v(s)$ be the normalized interval distribution inside that view. In this experiment every request is answerable. Its address has probability $b_v r_v(s)$.

## What the second loss teaches

Let the true address law be $p_v q_v(s)$. In natural logarithms,

$$
\mathbb{E}[-\log(b_v r_v(s))]
= \mathbb{E}[-\log r_v(s)] - \sum_v p_v\log b_v .
$$

The first term supplies no direct information about $b$. For example, suppose each of two views contains one possible answer. Within-view loss is zero for both. Priors of $(3/4,1/4)$ and $(1/4,3/4)$ nevertheless select different marks. A shared network can change its view scores indirectly from local training.

The second term identifies $p$ in the following sense. For normalized $p$ and strictly positive normalized $b$, any mismatch makes the term strictly greater than the entropy of $p$. Sum the inequalities

$$
p_v \log(p_v/b_v) + b_v - p_v \ge 0
$$

with the zero-probability summand interpreted as $b_v$. Each mismatch makes at least one summand positive and the linear terms cancel. This also covers a deterministic annotation. When some $p_v$ are zero, strictly positive predictions can approach the infimum without reaching it. This result describes expected loss. It gives no assurance of better extraction on an unfamiliar page.

[Lean source](../../../research/formal/ArticleViews.lean) · [Kernel report](kernel.json) · [Implementation](../../../research/article_views/law.py) · [Tests](../../../tests/test_article_views.py)

The tests compare values and gradients against a flat distribution over all legal addresses, check that a common offset leaves each view distribution unchanged, and check seams, publisher boundaries and multiple answer locations. The proof treats real probabilities and finite sets. It makes no floating-point or optical accuracy claim.
