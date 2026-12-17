# When two cuts quote the same drawing

[Layer](../../../equisymbol/visual_boundaries.py) · [Lean 4.12](../../../research/formal/StreamDrawingCuts.lean) · [Kernel audit](axioms.json) · [Numerical tests](../../../tests/test_visual_boundaries.py)

## The decision

Consider a line, one proposed center and a direction. For a radius $r$ let $S(r)$ be the set of columns from the center through $r$ that contain nonzero ink, in absolute position. The mark retains its original intensities. Two distances quote exactly the same ink in this direction if and only if their counts $|S(r)|$ agree. As a distance grows, earlier columns remain in view, so the sets are nested. For nested finite sets, equal cardinality implies equality. This also holds when the center column is empty, as can happen between strokes.

Let $p_r$ and $q_t$ be the left and right probabilities conditional on this center. With the two independent side heads, the probability of returning the addressed ink with side counts $i,j$ is

$$
\sum_{r:|S_L(r)|=i}\sum_{t:|S_R(t)|=j}p_r q_t =
\left(\sum_{r:|S_L(r)|=i}p_r\right)
\left(\sum_{t:|S_R(t)|=j}q_t\right).
$$

Sharing the center causes no ambiguity because the center is fixed. Maximizing the two sums separately gives a most probable ink selection. The implementation scans the two rays once instead of enumerating all pairs of radii. The positive scale common to each head can be dropped. Ties use the first, nearest cut in the winning group. Return the original rectangle after trimming empty horizontal margins. No scoring rule needs the name of the sign.

## A difference in decisions

Suppose the five outward columns of one ray have ink states 1, 1, 0, 0, 1. The candidate distances 0 through 4 have respective probabilities .35, .20, .19, .18 and .08. A most probable radius ends at the first column. The second column belongs to the more probable **ink** selection, with mass .57, because continuing through either of the following blank columns leaves that selection unchanged. This inequality says nothing about how often the winning group is actually correct on a new page.

The training loss sums the probabilities of all exterior cuts through the correct margin. Penalties for a different ink selection survive. The tests compare the pooled decision with direct enumeration for every six-column occupancy pattern, at each of its six centers. The gradient check includes a blank training row.

## Limits

The seven kernel-checked statements cover nesting, identification by count, agreement on every ink column, nonnegativity, factorization, optimality and scaling. These are conditional decisions for a fixed line and center under a product law. The result does not justify independence of the learned sides. It confers no guarantee about line grouping, center detection, overlapping proposals, floating-point ties or the question the language model answers. The experiment separately tests the intervention and the extra contribution of pooling.
