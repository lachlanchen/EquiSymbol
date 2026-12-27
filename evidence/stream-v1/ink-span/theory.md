# When should an eye commit to a single symbol?

[Seven Lean results](../../../research/formal/InkSpan.lean) · [Kernel replay](proof.json) · [Question and decision](protocol.md)

An eye assigns weights $q_i$ to shapes with vectors $v_i$. The reader receives $\sum_i q_i v_i$. This has the same meaning whether we identify the shape class by an integer or by a vertex of a regular simplex. A change of basis cancels when the columns and weights travel together. Identical printed forms have a common visual class.

## Cost of early commitment

Fix the available view. Let $p$ be the true conditional distribution over shapes and let $m(p)$ be their vector average. For squared representation error the excess cost of committing to any single shape $h$ over carrying the optical average is exactly

$$\|v_h-m(p)\|^2-\|m(q)-m(p)\|^2.$$

In each coordinate the average squared distance to a proposed value contains a second moment of the true class. That moment cancels in a comparison. Summing coordinates proves the identity even for coincident vectors. The true conditional average minimizes this loss. The model can still be wrong about $p$. In particular the effect on endpoint selection has no fixed sign. A hard choice can be better under a miscalibrated eye. This is why the experiment retains both optical paths from one checkpoint.

## What a small latent error can guarantee

On unit vectors the squared error is twice the cosine loss. The squared change of a fixed linear projection is at most the squared head norm times the squared **raw** representation error. For unnormalized states the corresponding lengths must be included. The code predicts masked contextual states, while the task scores endpoints with all marks in view. A low training cosine loss alone cannot certify a correct answer.

A sufficient condition for stability on a common set of interval candidates is an endpoint margin greater than $2(a+b)$, with $a,b$ error bounds on every start and end score. The old winner can lose $a+b$, and its closest rival can gain that much. The candidate includes the window address. Changing the set of recognized marks or the partition between question and passage can change the candidates. The theorem cannot excuse a missed letter.

## Why 127 repeated sites suffice

For an output cap $c$ and context capacity $r\ge c$, advance a full window by $r-c+1$ sites. Given a nonempty half-open interval of length at most $c$, either it fits the first window or its start is at least this stride. Subtracting a stride decreases the starting position. The induction also establishes that a selected later window is preceded by one that ended before the last source position. The reader can therefore stop at the first window reaching the end. The bound uses visible positions after segmentation. With a cap of 128 the overlap is 127.

The kernel replay covers the statements above. Coordinate transport, finite-precision predictions, and the equivalence of the printed and original pixels require the executable checks. The proofs do not establish that a model knows the correct span.
