# When can a short list decide which printed column to show?

A question supplies a finite set of proposed names with weights \(q_x\). Failed optical proposals keep their mass outside this set. A page supplies weights \(p_{bx}\) over all names. The dense score for book page \(b\) is

\[
S_b = \sum_{x} q_x p_{bx}.
\]

In serving, keep only a subset \(K_b\) of page entries, with \(c_b\) an upper bound on each omitted entry. The implementation uses the 32 largest probabilities and the 33rd probability. Write \(L_b\) for the sum over retained names and \(M_b\) for the sum of question weights absent from that list. Subtraction of the retained query mass from total proposed mass gives \(M_b\), even if that total is below one. Each omitted term is nonnegative and at most \(q_x c_b\). Hence

\[
L_b\le S_b\le L_b + M_b c_b.
\]

A lower bound above the score of a uniform page and strictly above every rival upper bound certifies the same unique winner for the dense calculation. A sufficient dense margin between two pages is the sum of their interval widths. The guarantee concerns the recorded scores. A misread question or a missed drawing can produce an incorrect answer even for a certified winner.

The directory compares integer products of the binary fractions supplied by the readers. Ties are inconclusive. A separate check requires a strict majority on one question reading. The [verifier](../../../research/book_history/seal.py) constructs the dense score from the complete page distributions on the same query proposals, then tests both inequalities and the actual winner. It also compares the returned images to a fresh PDF render, before joining the review.

## Exchanging two instructions

Consider two requests with identical multisets of characters and different correct page addresses. A deterministic address rule using that multiset cannot answer both. Even a random rule with the same distribution on both requests has joint success at most \(pq\le 1/4\) for independent draws, since the two answers are disjoint and \(p+q\le 1\). Success in both prints has probability at most \(1/16\) when all four draws are independent, even if the rule has a different distribution in each print.

This is a constraint on a character-multiset rule. A page includes spacing, line breaks, neighboring shapes and other cues. A success by a visual reader does not identify which cue was used or establish general language comprehension.

The [eight Lean results](../../../research/formal/BookHistory.lean) cover the omitted mass, interval, strict decision, sufficient margin and reversal constraints. The [audit](kernel.json) records the checker and axiom dependencies. They do not verify the vision model, Python or particular dataset.
