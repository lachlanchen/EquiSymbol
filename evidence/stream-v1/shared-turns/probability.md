# The probability of a visible refusal

Suppose a training question has no usable answer on the page. One collection records it as absent. Another writes a word that means no answer was found. We keep the training word's own image and treat these two responses as one visual action. A quotation of the same letters at a particular page address remains a distinct action.

[Reader and objective](../../../equisymbol/shared_turns.py) · [Thirteen Lean results](../../../research/formal/SharedTurns.lean) · [Kernel check](kernel.json)

## A constant amount of evidence across page lengths

Let the weights of the views be the fractions $p_v$ of allowable starting positions that each view owns. Write $g_v$ for the log weight it gives the word. The desired global weight of the refusal is

$$
  1+b=1+\sum_v p_v\exp(g_v)
     =\sum_v p_v\exp\{\log(1+\exp g_v)\}.
$$

This identity needs $\sum_v p_v=1$. Overlapping views can each examine nearby text, but an interval belongs to the view that owns its start. A reader can apply one softplus per view while keeping the existing arithmetic for pooling and selection. Length alone adds no extra votes to refuse. For example, a quotation of weight 1.5 beats each of two routes of weights 1 and 0.75. It loses to their combined weight of 1.75. Every other action keeps its own numerator and the same global normalizer.

## What a collection label can cost

For a rejected example with annotated route of weight $r$ and the other route of weight $s$, using the annotation changes the loss at fixed parameters by

$$
  (\log Z-\log r)-(\log Z-\log(r+s))=\log(1+s/r).
$$

This difference is the cost of predicting the tag given the visible response. On two identical inputs with opposite annotations the sum of the excess losses is at least $\log 4$, since $(1+b)^2\ge4b$. Equality holds at $b=1$. This is a bound on the extra information requested from a learner in that hypothetical collision. It does not assert that the five training collections contain such pairs.

Let $x=\log b$ and let $w>0$ be the total weight of the other actions. When the label specifies the unit route, the derivative of the tagged loss with respect to $x$ is $b/(1+b+w)>0$. With the shared response it is $b/(1+b+w)-b/(1+b)<0$. At fixed $w$ gradient descent would move this log weight in opposite directions. Training also moves $w$ and changes the shared features. Whether the simpler target improves held responses needs the [matched experiment](protocol.md).

The proofs concern positive finite real weights. They do not certify the floating-point networks, annotated locations, source interpretation or correctness of any output. [Numerical fixtures](../../../tests/test_shared_turns.py) check the gradient for each label type, the selection reversal and unequal view widths.
