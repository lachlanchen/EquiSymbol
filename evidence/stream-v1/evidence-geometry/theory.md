# What a picture of the two ends adds to a reading

[Proofs](../../../research/formal/StreamGeometry.lean) · [Lean 4.12 check](theory.json) · [Objective](../../../research/evidence_geometry/geometry.py) · [Numerical tests](../../../research/evidence_geometry/test_geometry.py) · [Learning design](protocol.md)

Suppose that on four consecutive glyphs a reader gives equal probability to intervals [0,2] and [1,3]. Another reader chooses between [0,3] and [1,2] with equal probability. The two readers agree on the start distribution, end distribution and mean answer length. They never select the same answer. Comparing the endpoints separately would miss the error.

## How to compare intervals without listing all pairs of intervals

Write $a=(i,j)$ for an answer and $x_a,y_a$ for the intact reader's feature vectors at its ends. The teacher and student assign probabilities $r_a,p_a$. Take the signed difference $d_a=p_a-r_a$. The proposed distance is one third of the sum of the squared differences in the means of three features, $x$, $y$ and $xy^\top$. Expanding the squares gives

$$
D = \frac13\sum_{a,b}d_a d_b
\big[(1+x_a^\top x_b)(1+y_a^\top y_b)-1\big].
$$

The proof of this identity holds for any finite answer set, including holes in the legal interval mask. It also shows why we can detect the exchange. If mass $t$ moves between opposite corners of a rectangle of start and end positions, the joint moment changes by $t(x_1-x_2)(y_1-y_2)^\top$. When $t$ and both differences are nonzero its squared norm is positive. Identical features can still hide errors. The supervised likelihood and posterior loss therefore stay in the model.

The learner forms none of the pairwise kernel matrix. It first computes $u_i=\sum_j d_{ij}y_j$ over legal ends, then $\sum_i x_i u_i^\top$. In a block of $W$ starts an answer up to $W$ glyphs long ends in that block or its successor. For $T$ positions and $C$ feature dimensions this takes order $TWC+TC^2$ operations. The program changes the stride of a padded strip of interval weights. It never stores an outer product for each possible interval. Numerical tests compare values and derivatives with a full matrix through 960 positions and cover incomplete blocks.

## Why a predictive loss can mislead

A student can see the same incomplete picture in two equally likely cases. For a choice between two answers let the intact teacher assign the first answer probabilities $r,s$. Let $w,z$ be the squared separations between the answer embeddings in each case, with positive sum. The predictive risk alone, up to a common factor, becomes

$$
R(p)=w(p-r)^2+z(p-s)^2.
$$

The unique minimizer is $m=(wr+zs)/(w+z)$ because $R(p)-R(m)=(w+z)(p-m)^2$. It equals the average probability only if the separations agree or the teacher's probabilities agree. The forecast can emphasize an especially distinctive hidden answer. This is a reason to compare against ordinary posterior learning and a control with displaced features. None of these identities proves an accuracy gain on new pages.

The [audit](theory.json) checks eleven declarations. It covers the finite real-valued identities and inequalities. The floating-point implementation, masking, learning dynamics and empirical generalization require separate checks.
