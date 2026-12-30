# Distilling a visual decision at the right address

An answer may occur several times. A digit on the total line and the same digit on the change line have distinct sources. In contrast, two windows voting for the same unlocated answer can be pooled into one choice. Choosing the correct granularity matters to both learning and evaluation.

## One probability space

Fix one question and its page. Normalize across the observed intervals and bank actions. For a teacher and a student write $Q$ and $P$ for the resulting laws. Within a view, the interval probabilities are a softmax over the valid endpoints. Each start belongs to one view, so the location identifies that view. Take the unnormalized view weight to be its fraction of owned starts times the exponentiated quote logit. A bank answer receives the sum across all views of that fraction times its exponentiated bank logit. One teacher and the student have a unit option to decline. Add it to the unknown bank row. Give an unavailable teacher route zero mass.

The quantity to learn is the cross entropy of **what can be returned**. To see why, let $u,v$ be two teacher weights for the same decline and $s,t$ the student's weights. Then

$$-(u+v)\log(s+t)\ \le\ -u\log s-v\log t.$$

Labelling the individual routes can charge the model for choosing between two identical replies. The [earlier analysis](../shared-turns/probability.md) shows the corresponding effect on the gradient from a single label.

## From the page to a single interval

Let $B$ have one class for a quotation and seven ordinary bank classes plus the common rejection. Conditional on a quotation, let $W$ be the view that owns its start and $S$ the interval in that view. The number of possibilities for $S$ may depend on $W$. With $H(q,p)=-\sum_i q_i\log p_i$ in nats, the Full term is

$$
H(Q_B,P_B)+Q_B(\mathrm{quote})\left[
 H(Q_W,P_W)+\sum_w Q_W(w)H(Q_{S|w},P_{S|w})
\right].
$$

Branches stops after the first term. The bracket can be evaluated one real window at a time. This avoids constructing the padded **document by window by start by endpoint** array. No top addresses are discarded. The [implementation](../../../equisymbol/reading_together.py) stores the valid windows in a single flat batch. Padding between documents carries zero weight. [Independent tests](../../../tests/test_reading_together.py) compare the value and all student derivatives to explicit enumeration with both kinds of teacher.

## What can the extra term protect?

For each positive student probability $p$ and nonnegative teacher probability $q$,

$$(\sqrt q-\sqrt p)^2 \le q(\log q-\log p)+p-q.$$

For $q>0$ apply $\log x \le x-1$ to $\sqrt{p/q}$. At zero teacher mass both sides equal $p$. Summing removes the linear terms. If the teacher prefers address $a$ to $b$, then

$$2[H(Q,P)-H(Q,Q)]<(\sqrt{Q_a}-\sqrt{Q_b})^2
 \quad\Longrightarrow\quad P_a>P_b.$$

Indeed reversing the order would require moving those two square roots by at least the displayed squared gap divided by two in squared Euclidean distance. The [six Lean results](../../../research/formal/ReadingTogether.lean) include this pairwise certificate and the window-dependent chain rule. The [kernel record](kernel.json) lists their axioms.

Swapping two unequal interval probabilities within one view preserves every branch weight. The branch loss alone therefore cannot enforce the same certificate. This is a pointwise bound on consistency with a teacher. The teacher can be wrong. Learning on other pages need not achieve the bound on a new page. The [evaluation](protocol.md) measures actual replies against human answers.
