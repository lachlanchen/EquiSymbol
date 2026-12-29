# Why evidence can cross a seam

A long printed line has one sequence of physical addresses even if the reader sees it through several fields. Reading a phrase twice near the edge of two fields should not give it two votes.

Let a question occupy $q$ positions, leaving a field of width $w=960-q$. When the passage exceeds that width, successive origins $l$ and $r$ differ by at most $w-191$. An answer can include its start and 95 further marks. Put the first start assigned to the second field at

$$
c=\left\lfloor (r+l+w-95)/2\right\rfloor .
$$

This places at least 48 spare marks to the left of the first start in the right field. Even the last start in the left field has enough room for a 96-mark answer and at least 48 spare marks to its right. Split the start addresses at every such boundary. Give the first and last blocks the outer page edges. Every legal interval lies in exactly one of the resulting lists. This includes a one-mark answer at the very end.

The [kernel proof](../../../research/formal/WindowReading.lean) establishes the cut inequalities and the implication from a disjoint start cover with enough right context to unique ownership of every interval. The [executable check](../../../tests/test_window_reader.py) verifies the constructor's cover and right-context premises for all 1,048,576 combinations of page and question lengths. These endpoint checks cover 201,463,832,576 legal locations, grouped by possible page and question lengths. This argument starts with a stream. A missed physical mark remains a missed mark.

## Training two ways to decline

Let $u_i$ be the fraction of starts assigned to field $i$. Let $b_i=u_i\exp a_i$, where $a_i$ is its learned evidence, and let $p_i$ be a conditional probability distribution over its intervals. An independent binary detector fires with probability $b_i/(1+b_i)$. A correct answer to this task requires either all detectors off, or just the detector owning a valid extract on and emitting that extract.

| Event | Independent probability | Conditional on at most one activation |
| --- | --- | --- |
| Decline | $1/L$ | $1/J$ |
| Emit interval $s$ of field $i$ | $b_i p_i(s)/L$ | $b_i p_i(s)/J$ |

Here $L=\prod_i(1+b_i)$ and $J=1+\sum_i b_i$. Conditional probabilities sum to one. The omitted independent outcomes have at least two activations. Their total weight before normalization is $L-J$, exactly $b_1 b_2$ with two fields. In the single-field case both losses agree. This also holds when any one of several physical intervals earns credit.

If the alternatives have positive combined weight, the independent loss exceeds the conditional loss by $\log L-\log J$. Write $R=\sum_{j\ne i}b_j$. The derivative of this excess with respect to $\log b_i$ is

$$
\frac{b_i R}{(1+b_i)(1+b_i+R)}.
$$

It is positive whenever there is another active alternative. Independent training therefore penalizes simultaneous evidence even on an example where multiple extracts are legitimate. This is a difference in the learning signal. On a frozen set of logits, conditioning alone cannot reverse a preference between two extracts.

For either constrained deployment one scalar and one best interval per view suffice to recover the most likely nonempty location. Comparing its log weight to a cutoff implements the decision without another scan. The score against silence differs from the probability of the selected location. In particular a positive log weight can coexist with many plausible rival spans.

The [15 checked results](kernel.json) use Lean 4.12 and real arithmetic. The tests independently enumerate active sets and differentiate their probabilities. Neither proof certifies the CUDA kernels, learned calibration, human interpretation or accuracy on photographs. See the [training schedule](learning.md) for the experiment testing the two losses.
