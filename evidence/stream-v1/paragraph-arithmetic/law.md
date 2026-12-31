# When does a second view count twice?

Write $w_i>0$ for the weight of a physical calculation $i$. The writer can see the first digit of one operand through $m$ possible windows and the first digit of the other through $n$ windows. There are $mn$ ordered ways to sight the two addresses even after fixing the order of the operands. Counting those ways independently multiplies the weight by $mn$. For example, duplicating the sightings of the second of two competing calculations with weights $3/5,2/5$ reverses their order.

In general, let $m_i$ be the positive multiplicity of each legal action. Equality of every normalized probability before and after duplication requires and suffices that $m_i$ be constant across actions. To see this, put $s=\sum_i w_i$, $t=\sum_i m_iw_i$. Cancelling $w_i$ in $w_i/s=m_iw_i/t$ gives $m_i=t/s$. One solution divides each identical contribution by its multiplicity. Our reader gives each physical address to one window and forms pairs **after** gathering those distinct sites. It can use two different printed occurrences of the same number. It cannot use one occurrence twice through two windows. Under different contextual scores in different views, choosing one owner is a modeling decision. The identical-contribution calculation does not settle that choice.

Relative order carries a separate invariance. Every set of addresses strictly below a given value stays the same after any strictly increasing change of scale. The same applies to the upper counts and adjacent comparisons. These are precisely the explicit features in [the rank channel](../../../equisymbol/number_places.py). The visual reader can still see the altered digits.

## Checking a recalculation

Let $p_i$ be the learned distribution over actions with the old operands. Keep it fixed. Change the attached values and execute the actions again. For one result $a$, its probability can move by no more than $u$, the sum of the action probabilities whose outputs changed. Sum the per-action inequality

$$
p_i \mathbf1[f(i)=a]\leq
p_i\mathbf1[g(i)=a]+p_i\mathbf1[f(i)\ne g(i)].
$$

If the original top two results were separated by more than $2u$, the top result stays strictly ahead of every competitor. The guarantee concerns execution with a fixed distribution. A new photograph or an edited page may change the distribution itself.

Seven statements in [Lean](../../../research/formal/PaperArithmetic.lean) carry the multiplicity, comparison and recalculation arguments. The [kernel record](kernel.json) lists the axioms of each. The proof establishes properties of real sums, leaving floating-point score verification, numerical recognition and the correctness of an operand choice to experiment.
