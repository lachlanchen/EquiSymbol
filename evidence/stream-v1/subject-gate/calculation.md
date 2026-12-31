# One pass over a line of possible subjects

A question can give two character names and ask for the second, or mention only one and describe a long history. Length alone does not settle which pointer to use. The gate in [this study](protocol.md) sees an ordered strip of visual features shared with Single. It learns from the type of question. Its intermediate peaks have no manually assigned subject labels.

### Factorizing the sum

Number the windows starting at zero. Let \(m_i\) indicate visible ink, \(g=3\) the minimum separation, \(d=16\) the number of relations. The head makes a positive singleton response \(A_i\) and two positive responses \(L_{ki},R_{ki}\) per relation. Multiply each by \(m_i\). Suppress blank locations, including padding. With \(N=\sum_i m_i\) and \(M=\sum_{i+g\le j}m_i m_j\), compare

\[
 a = \frac{\sum_i A_i}{N}, \qquad
 b = \frac{\sum_k \sum_{i+g\le j} L_{ki}R_{kj}}{dM}.
\]

Run Pair only when \(M>0\) and \(\log b-\log a+\beta>0\). The intercept \(\beta\) is fitted. Two distinct rows are possible for the left and right member, so reversing the order can change the decision. A pair of active sites need not represent two characters. The decision still relies on the learned visual features.

For each \(k\), the sum at right endpoint \(j\) is \(R_{kj}\) times the prefix of \(L_k\) through \(j-g\), or zero if the prefix is empty. Updating that prefix requires just one additional term when a position becomes eligible. The same identity applied to the mask supplies \(M\). This takes \(O(nd)\) operations for the relation sum. The vectorized implementation stores the prefix arrays. It does not allocate an \(n\times n\) relation matrix. This saving applies to the selector. Attention in a selected pointer has its own cost. Both sets of pointer weights must be available.

### What a switch has to get right

Write \(P\) for the requests routed to Pair, \(A(x)\) for the utility of always running Single and \(B(x)\) for that of always running Pair. On any finite list the switch beats both fixed choices in total utility exactly when

\[
 \sum_{x\in P}(B(x)-A(x))>0,\qquad
 \sum_{x\notin P}(A(x)-B(x))>0.
\]

One side counts the value of switching and the other the value of staying. The loss relative to the better choice on a particular request is the positive part of the missed difference. When both choices fail, even perfect recognition of the question type need not earn any credit. The four-request success criterion also depends on which questions fail together. It must be measured on complete groups.

The [Lean file](../../../research/formal/SubjectGate.lean) proves the index relation, prefix recurrence, single and multiple relation sums, mask count identity and two utility statements over real numbers. The [seven kernel records](kernel.json) give source and dependency hashes and axioms. The [tests](../../../tests/test_subject_gate.py) compare real-valued operations in binary64 against explicit enumeration on every six-position mask, including reverse gradients. They include an asymmetric reversal and the no-pair path. These checks do not prove floating-point equality on arbitrary inputs, identify the latent factors as human attention, or establish any empirical improvement.
