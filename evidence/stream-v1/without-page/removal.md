# What the reader retains when a page disappears

A physical page may contain a title, two columns and a footnote. These fields are separate observations. For removal, group them by page in source order. First recognize the original marks. Freeze the visual features, field boundaries and neural outputs that would be reused across requests. Only the competition for the reply changes. A fresh optical reading of a shortened PDF is a further check.

## The normalizer

A field $i$ with $n_i$ marks has a best unnormalized quotation $p_i$, total quotation weight $t_i$ and eight inventory weights $b_{ik}$. These are the exponentials of the [document reader's log scores](../reading-volume/sufficient.md) before the document prior. Its start-uniform policy applies a factor $n_i / \sum_j n_j$. Given the surviving fields $S$, the denominator before that common division is

\[
Z_S=\sum_{i\in S} n_i\left(t_i+\sum_k b_{ik}\right).
\]

The best surviving quotation has weight $\max_{i\in S} n_i p_i$. An inventory entry has weight $\sum_{i\in S} n_i b_{ik}$. Divide the winner by $Z_S$ to get its probability. Subtract $\log\sum_{i\in S}n_i$ from $\log Z_S$ to recover the log partition returned by the ordinary reader. Dividing the scores on each page by their own sum before merging would change the decision.

## Two passes

Carry the sum of lengths, total quotation weight, inventory weights and two leading quotations with their global addresses. The runner-up supports a numerical tie check. Process fields from both ends, storing the exclusive prefixes and suffixes. To remove consecutive fields $a,\ldots,b$, join the summary before $a$ to the summary after $b$. Use retained lengths in the log partition. The two-sided calculation avoids subtracting nearly equal exponentials when most votes are on the page being removed.

With $n$ fields, $p$ pages and $K$ inventory entries the reductions cost $O((n+p)(1+K))$ operations and $O(n(1+K))$ storage. The implementation uses log-domain sums. Near ties and unsafe reductions call the original scorer, adding at most $O(n(1+K))$ per fallback. The [Lean development](../../../research/formal/WithoutPage.lean) proves the exclusive scan for any additive monoid, including vectors of masses. The [kernel record](kernel.json) lists its dependencies. A separate [implementation](../../../equisymbol/page_effect.py) carries the upper order statistics. The proof makes no assertion about processor rounding.

## Which answer can change?

Consider two outcomes $a,b$ with original weights $M_a,M_b$ and contributions $v_a,v_b$ from the page being discarded. Outcome $b$ can catch up precisely when

\[
M_a-M_b \le v_a-v_b.
\]

All contributions are nonnegative. If the winning quotation survives, it loses no votes. It therefore keeps its lead, including its earlier address in a tie. Its normalized probability can only increase. A changed location counts as a changed decision even if the two printed strings look alike.

An inventory response can be supported by many pages. Let its original lead over the runner-up be $g>0$. Each page capable of overturning it must contribute at least $g$ to its weight $M_a$. These contributions come from disjoint fields, so at most $M_a/g$ individual pages can change the decision. For instance a reply with mass 0.60 against a runner-up of 0.25 can lose to a rival on removal of at most one page. The unit is the original document throughout. A page's quotation share and its contribution to a learned response are distinct.

These are consequences of the proposed score law. They place no restriction on whether the surviving reply answers the question. Removing a second page on top of the first is a different intervention.
