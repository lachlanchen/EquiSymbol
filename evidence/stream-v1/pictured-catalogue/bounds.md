# When can the reader stop looking for another heading?

[Design](protocol.md) · [Lean source](../../../research/formal/VisibleCatalogue.lean) · [Kernel report](proof.json)

A page has one key. The reader can write that key as a whole character, as several actions that together give the character, or as a mixture of the two. Even if two histories leave the same bytes on the paper, the language model can have different internal states. Count their probabilities separately. The event requires an immediate stop after the name. A path that continues into a longer answer does not open a page.

## A test with a converse

Let $L_y$ be the total probability already seen for a completed heading $y$. At the frontier, each unfinished history $p$ has mass $m_p$. No history here is an ancestor of another. For a history and a name, let $C_{py}$ be one if the history can still lead to that exact byte string followed by a stop. Use all supported spellings. The two ends of the interval for a heading are

$$
    L_y,\qquad U_y=L_y+\sum_p C_{py} m_p.
$$

A continuation may spend a history's mass on any of its compatible names or leave the catalogue. Each allowable increase in the name probabilities is the sum over such allocations. Therefore **one and the same name $w$ is the unique winner for every admissible allocation if and only if**

$$
    L_w > \max_{y\ne w} U_y .
$$

For sufficiency compare the two bounds. For necessity choose a rival. Give every compatible unfinished history entirely to that rival and let the remaining histories leave the catalogue. This spends no more mass than is available and attains $L_w-U_y$ as the actual margin. Different rivals can need different continuations. This statement concerns the full class of allocations with the recorded support and a possible exit. The true frozen network is just one continuation. The equivalence makes no claim about detecting every true winner with limited access to that network.

When a node is expanded, its immediate completions for $y$ plus its children compatible with $y$ have mass at most that of the parent. Thus $L_y$ never decreases and $U_y$ never increases. The test is at least as strong as adding all unresolved mass to the runner-up. Any disjoint spelling of the same name is included in the total. The prefix test can safely discard the mass of other strings even if the model is uncertain between them.

## Calculation

For a logit $z_i$ let $w_i$ be $2^{44}$ times the measured binary64 exponential of $z_i-\max z$. Use the positive integer weight $1+\lfloor w_i\rfloor$. Exactly 151,645 weights determine the denominator $d$, including both endings and all content, regardless of which tokens can still lead to a legal name. The sum fits into signed 64-bit arithmetic. Intermediate path products use unbounded integers.

A ledger stores all $L$ and $U$ numerators on a common denominator $D$. Suppose the history removed from the frontier has numerator $m$. For a possible name with old upper numerator $u$, aggregate the new legal child and terminating weights for this name into $k$. Its new numerator at denominator $Dd$ is

$$
    d u - m(d-k).
$$

A name may have more than one permissible next action at a given position. For an incompatible name, just scale the numerator by $d$. The proof verifies the resulting fraction. Only the largest sixteen children of a branching node need enter a list for the next sixteen visits. Each other child has at least sixteen siblings ahead of it in the fixed priority order. All their mass still enters the bounds.

## Stability with respect to the integer approximation

The added weight per action is between zero and one. Since the largest original weight is $2^{44}$, the fraction of added mass is at most $\epsilon=151645/2^{44}$. If two conditional event probabilities at every child differ by at most $c$, the corresponding expectations differ by at most $c+\epsilon$. The one-step result uses the fact that a probability lies in $[0,1]$. The horizon result iterates that bound.

A single Han character needs at most four nonempty byte pieces. In five decisions including stop, the error for its whole event is at most $5\epsilon$. A certified margin above $10\epsilon$ preserves the strict result also under the normalised unrounded weights. This comparison fixes the measured logits, exponential values and the conditionals at a given history. It does not compare hardware, cache implementations or thought experiments involving a different model.

## Which end comes first?

Four presentations independently exchange the earlier and later descriptions and their command marks. In the signed older-first score difference, additive biases for a particular mark or a particular position each occur twice with each sign. Even a signed product term alternating on just one exchange sums to zero. The mean retains the assignment-invariant component. No such symmetry ensures that the invariant component is correct.

To repeat the standalone checks from the repository root, with Lean 4.12.0 and the existing mathlib checkout, run

```sh
python -m research.check_stream_theory VisibleCatalogue
```
