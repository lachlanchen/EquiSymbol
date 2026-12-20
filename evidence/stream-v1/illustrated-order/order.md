# A directional model over original marks

[Lean source](../../../research/formal/IllustratedOrder.lean) · [Kernel report](proof.json) · [Numerical checks](../../../tests/test_illustrated_order.py) · [Optical model](../../../equisymbol/visual_dialogue/visual_order.py)

Suppose a book page has rows $I$. The image of each caption supplies two real numbers $b_i$ and $u_i$. The image of the question supplies a direction $d$ equal to $1$ or $-1$. Write $p_i=1/(1+\exp(-b_i))$ and $w_i=\exp(d u_i)$. A reply consists of the original drawings in a sequence $a=(a_1,\ldots,a_k)$ without repetition, followed by a stop. Let $T$ denote the set of addresses used.

$$
P(a)=\prod_{i\in T}p_i\prod_{i\notin T}(1-p_i)
     \prod_{j=1}^k\frac{w_{a_j}}{\sum_{r=j}^k w_{a_r}}.
$$

For an empty answer the last product is one. At each choice the system removes the address recovered from the transmitted image, so the next denominator only covers the remaining originals. Independence applies to inclusion across rows. Selection of the next original depends on which drawings remain. The order factor is the [Plackett–Luce ranking model](https://doi.org/10.2307/2346567). The application here separates three failure modes in a visual writer by changing the scores, selected drawings or order independently.

### Probability and stop

The total mass of completions of a set $S$ is one as soon as the budget allows $|S|$ choices. This follows by induction on the remaining budget. At an empty set the answer has already stopped. At a nonempty set each child has one fewer address, so its mass is one and the weighted sum of child masses is one. The membership products over all subsets sum to $\prod_i(p_i+1-p_i)=1$. These are `walk_complete` and `joint_complete`. The assumptions are distinct transport addresses and positive choice weights. In particular, a tie in predicted score need not merge two originals. Book preparation merges identical visible rows before selection.

### The two decisions

The cost of including a row is $1-p_i$ in expected membership errors, whereas omitting it costs $p_i$. Thus positive $b_i$ selects a minimum-risk set. This is `best_membership`.

Consider two successive weights $a<b$ in a proposed order with suffix weight $S$. Their product of conditional probabilities is $ab/((a+b+S)(b+S))$. Swapping them replaces $b+S$ by $a+S$ and leaves the other factors unchanged. All multipliers are positive, so a strict inversion costs probability. Inserting a weight into its descending position can only improve the probability. Inducting over the list then gives `conditional_mode`, including repeated weights and empty lists. The proof works for the actual list lengths and for longer lists. The emission rule can sort once and subsequently read back each original, with no search over factorially many orders.

The two decisions optimize different losses. For instance with two inclusion probabilities of 0.6 and equal choice weights, the two-drawing set has probability 0.36, but each ordered reply has probability only 0.18. A specified one-drawing reply has probability 0.24. The chosen rule would include both. The experiment therefore measures complete answers and their selected sets separately. These exact-real proofs do not establish that a photographed question was read correctly or that a caption determines the date of an object.

### Checks

The kernel checked ten results in Lean 4.12. The checker rejects proofs depending on declarations outside its standard axiom list. A separate test adds the probabilities of all sixteen possible stopped sequences on a three-entry page in each direction. It also verifies the gradient for an empty answer with padding, feedback on a multiset supplied by a previous writer, and agreement of the initial visual address outputs with the earlier pointer.
