# Teaching across different segmentations

[Experiment](protocol.md) · [Target in code](../../../research/visible_language/learning.py) · [Grid](../../../equisymbol/visible_language.py) · [Lean](../../../research/formal/StreamGridPrediction.lean) · [Kernel audit](axioms.json)

The instructor reads groups of marks chosen by a lexical model. The student uses three adjacent marks at a time. Supervising a triple by the word at its centre would discard one or both flanks where the groups differ. The alternative here is to line up their original mark addresses. No word number enters the optical reader.

Let $H$ be one nonempty hidden group, $p_H$ the prediction projected to the teacher width, and $y_i$ the contextual vector at mark $i$. The teacher repeats a word state at its constituent marks, subtracts the mean of the passage states weighted by mark count, then normalizes each vector. Let $\bar y_H$ be the average of the resulting vectors on $H$.

$$
\sum_{i\in H}\|p_H-y_i\|^2 =
|H|\|p_H-\bar y_H\|^2 + \sum_{i\in H}\|\bar y_H-y_i\|^2 .
$$

The cross term vanishes because the centred vectors sum to zero. The mean uniquely minimizes this loss. If the group covers two marks of a word and one mark of its neighbour, the mean weights the two states by $2/3$ and $1/3$. The same derivation applies to any finite collection of overlapping words. The provided [nine results](axioms.json) establish the positive count, centering, scalar decomposition and minimum, identity with word overlap counts, vector excess and the change in loss between arbitrary predictions.

The second sum contains no student parameters. A memory-saving implementation can therefore use one weighted average per group and discard this term for optimization. Weight each group by its **actual** number of marks and divide by the total count of hidden marks in the example. This also specifies the gradient at the prediction, $2 |H| (p_H-\bar y_H)$ before division. The implementation evaluates the expanded sum and skips an empty mask. Its [test](../../../research/visible_language/test_grid.py) compares the two formulations including a final short group.

This identity explains a limitation of comparing training losses. Rotating the teacher vectors within a passage can change which words meet inside a triple. In particular, the irreducible within-group term can change, even though the set of teacher states is preserved. Only the held reading task can establish a benefit of getting that correspondence right.
