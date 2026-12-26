# Can one difficult mark spoil an answer?

For a passage and one question we know a particular sequence of actions that writes the answer. The writer sees the page as an image. During teaching, the prefix is the prescribed sequence. During a test, each action goes through the glyph packet and the writer gets back the marks it made. Complete success includes choosing an ending. A good average over easy positions can hide an error at one of the remaining positions.

## A sufficient condition

Index all the positions on the two prescribed paths by $i$, including each ending. Both paths begin at their own image. Let $p_i$ be the prescribed action's probability at the prescribed history, normalized over every valid next action. The full distribution includes ordinary writing and both legal ways of ending. In the proof $0<p_i\leq 1$.

Define the sum of the odds against the prescribed choices and the tilted loss

$$
Z = \sum_{i=1}^n (p_i^{-1}-1),\qquad
L = \log\left(\frac{1}{n}\sum_{i=1}^n p_i^{-1}\right).
$$

Then $Z=n(\exp L-1)$. If a greedy path diverges, consider the first wrong step in its own printing. The history agrees up to that step, so a competing action must receive probability at least $p_i$. Distinct actions cannot together receive more than one. Hence $p_i\leq 1/2$, and this step alone contributes at least one to $Z$.

Consequently $Z<1$ guarantees both complete paths. More generally the number of prescribed positions with $p_i\leq 1/2$ is at most $Z$. Equality can admit a tie at one position. If a change of print increases every odds ratio by at most a factor $K$, then $KZ<1$ suffices for that print too. Such a bound on changes of odds is a hypothesis. Preserving the input pixels does not imply it.

[Lean source](../../../research/formal/CompletePath.lean) · [Nine checked declarations](proof.json) · [Gradient and boundary tests](../../../tests/test_complete_path.py)

The proof covers real arithmetic, including the induction at the first possible error. It assumes the same legal decision rule on a matching prefix. The caller must check image feedback and a sufficient budget of positions. A noisy camera, a shorter budget, finite precision, an alternative segmentation or a different acceptable answer can separate this condition from measured accuracy. Even probabilities below one half can win when many rivals divide the remaining mass.

## Training two readers

Put $f_i=-\log p_i$. Differentiating gives $\partial L/\partial f_i = p_i^{-1}/\sum_j p_j^{-1}$. The derivatives add to one, so every question retains equal total weight. Within a question, a position with probability 0.1 receives five times the weight of one with probability 0.5. Ordinary mean log loss assigns both the same weight.

This is unit [tilted empirical risk](https://arxiv.org/abs/2007.01162) (Li and colleagues) applied *within one answer and across two prints*. We compare it with uniform weighting on exactly the same pictures, targets and update order. The [model code](../../../equisymbol/visual_dialogue/complete_path.py) evaluates a log-sum-exp and avoids forming the reciprocals. The registered comparison concerns complete free answers. High weight on an anomalous target can also hurt.

[Evaluation plan](protocol.md) · [Two fits](../../../research/whole_passage/train.py) · [Separate recount](../../../research/whole_passage/recount.py)
