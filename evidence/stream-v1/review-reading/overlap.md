# Choosing one continuous quotation from several plausible readings

An answer must fit on the source. Suppose two adjacent marks stand for the whole answer with probabilities 3/5 and 2/5 respectively. The best single mark earns 3/5 in expected F1 of positions. Printing both earns 2/3, even though this longer answer has probability zero. An answer can be optimal for overlap and improbable as a complete string. That example also shows why this rule can introduce an unwanted qualification or a wrong quantity.

## What the reader computes

Condition on the event of quoting. Each candidate start has one owning window. Let $p(s,h)$ be the joint mass of start $s$ and length $h$, after multiplying conditional interval mass by window probability. All intervals refer to the original ink positions. Repetitions at two positions remain distinct. Invalid intervals must have zero mass.

For a true interval $B(s,h)$, an allowed quotation $A$ of length $k$ and address $i$, put

$$
C(i,h)=\sum_s p(s,h)\boldsymbol{1}[i\in B(s,h)].
$$

The useful identity is

$$
\begin{aligned}
U(A)
 &=\sum_{s,h}p(s,h)\frac{2\lvert A\cap B(s,h)\rvert}{k+h}\\
 &=\sum_{i\in A}\sum_h \frac{2 C(i,h)}{k+h}.
\end{aligned}
$$

It follows by writing the intersection size as a sum of indicators and interchanging the finite sums. Conditioning on length matters. A mark that occurs in ten long answers and one that occurs in ten one-mark answers with the same probabilities need different weights.

For a page of $n$ marks with lengths up to $H$, add each mass to its start and subtract it just past its end in the appropriate column. One cumulative sum gives $C$. Compute the inner sum for each possible output length. A second cumulative sum gives the utility of every interval from two prefix values. This takes $O(nH^2)$ arithmetic and $O(nH)$ storage, compared with $O(n^2H^2)$ pairs of predicted and true intervals. The best valid contiguous action therefore has at least the predicted positional utility of the most probable interval. This is a constrained application of [Dembczyński and colleagues' F-measure method](https://proceedings.neurips.cc/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html).

For two joint distributions $p$ and $q$, every action's expected utility changes by at most $\sum_{s,h}\lvert p(s,h)-q(s,h)\rvert$, because each reward lies between zero and one. A gap larger than twice that sum between a winner and every rival preserves the winner. The guarantee requires the same set of addresses and allowed actions.

## Scope

The [Lean file](../../../research/formal/InkOverlap.lean) proves the intersection count, bounded reward, decomposition, interval prefix formula, comparison, sensitivity, strict preservation and two-mark example for real arithmetic. A [kernel check](kernel.json) lists each result and its axioms. The [implementation](../../../equisymbol/ink_overlap.py) uses binary64. Floating-point ties, calibration, abstention, page reading and correspondence to annotated words need separate checks. Even the exact maximum under the model has no automatic guarantee of factual correctness, higher word F1 or better human judgments.
