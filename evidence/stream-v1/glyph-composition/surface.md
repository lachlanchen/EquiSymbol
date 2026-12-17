# Writing from the marks on the page

[Question](plan.md) · [Two test populations](population.md) · [Network](../../../equisymbol/glyph_composition.py) · [Occurrence index](../../../equisymbol/visible_spans.py) · [Formal arguments](../../../research/formal/StreamComposition.lean) · [Checks](theory.json)

Suppose a drawing has no assigned character code, or two editions give their drawings the same name. The writer can request a contiguous sequence of original rectangles. Even when several sources could have supplied the same sequence, the answer can carry exactly the marks the reader saw. Which source it came from is a separate question.

## One step of writing

For an input of $n$ marks, a learned gate chooses between stopping, one source rectangle, a longer source interval and three literal pictures. The [three literals](training.md) suffice for the otherwise unwritable parts of the training replies. A new mark can always be returned if it is visible on the input. A mark absent from the input and the palette cannot be invented by this head. It is a quotation and composition model.

Let $g$ be the normalized gate, $p_i$ the softmax over single positions and $A_i,B_j$ the exponentials of two further sets of scores. Positions start at zero and both endpoints belong to the interval. With the long gate disabled for $n=1$, the copy probabilities are

$$
  P(i)=g_{\rm single}p_i,\qquad
  P(i,j)=g_{\rm long}\frac{A_iB_j}{Z},
  \qquad Z=\sum_{i=0}^{n-2}A_i\sum_{j=i+1}^{n-1}B_j.
$$

A strict backward suffix sum computes the denominator. Positive potentials give $Z>0$ for $n\ge 2$. Each gate and pointer logit passes through $12\tanh(x/12)$ to bound the exponentials during training and scoring. Factorization makes normalization linear. It also restricts the model. Where two starts admit the same two finishes, their relative finish preferences must agree.

An action emits a sequence $v$ of whole displayed marks. Add the probabilities of **all** ways of making it, including overlapping occurrences and any matching literal. The resulting distribution on visible actions is normalized because these sets partition the routes. For a fixed segmented answer ending with a stop, the loss in natural units is

$$
 -\sum_t \log\sum_{a:\ {\rm display}(a)=v_t} p(a\mid v_{<t},x).
$$

At each step we feed back the width and the optical readings at the two endpoints and at one and two thirds of the distance, rounded down from the start. Repeating a single mark four times supplies the same feedback for a literal and a copy. Different strips can share these limited features. The only equality required here is that routes displaying the *same* strip have identical feedback. Their continuation laws agree. Expanding a product of finite sums then gives exactly the sum over all compatible route histories. This argument fixes the boundaries. A split strip changes both the history and the number of decisions.

[Gu and colleagues](https://arxiv.org/abs/1603.06393) developed a neural copy mechanism. [See, Liu and Manning](https://arxiv.org/abs/1704.04368) combined generation with probability at matching source positions. [Panthaplackel, Allamanis and Brockschmidt](https://arxiv.org/abs/2006.04771) learned text span edits, accounting for alternative segmentations. Here equality is defined on arbitrary visible rectangles and the segmentation is supplied. We study the training consequence of pooling **physical origins within each segment** and an exact search for its most likely display.

## Which spans need a score?

The best single long route can be found by keeping a prefix maximum of $A$ and evaluating one product for each finish. Every nonrepeating strip has just its individual score. A nonrepeating strip that wins after grouping must therefore already maximize the individual score, since every individual score is bounded by its group sum. Keep one strongest individual and all repeated classes to recover the global maximum value. When the strongest individual belongs to a repeated class, count its mass only as part of its class.

Start by grouping identical rectangles, retaining full dimensions and pixels. Only extend prefixes found at least twice. Two locations have the same extension exactly when the prefixes and their next marks agree. This visits every repeated class including overlaps. For example, in three identical marks, the two adjacent pairs are both valid. The index takes expected $O(n+R)$ work with hash tables, where $R$ counts **occurrences** in repeated long classes. One greedy decision takes $O(n+R)$ work on this index, in addition to the neural network. $R$ can be quadratic on a solid run. The writer still pays for attention and a fresh decision after every emission.

Use the first source occurrence as the display witness for equivalent origins. A tie between gates after grouping favors stop, then a single rectangle, then a longer strip. Within the short group take the earliest source position followed by literal order. Within the long group prefer the earliest finish of the first occurrence, the larger start factor and then the earlier start. The witness is an available address, not proof that this address alone caused the response. Exact search here concerns one greedy action. The whole answer need not maximize joint probability.

## What the checks establish

[Nine Lean results](theory.json) cover the suffix recurrence, positivity, normalization, prefix maximum, extension identity, singleton score, retained maximum, ties and the route-history sum in real arithmetic. They do not verify the floating-point program or its accuracy on books. The [independent dense implementation](../../../research/glyph_composition/test_composer.py) enumerates every legal pair for all 510 binary inputs of lengths one to eight with sampled scores, in both search modes. It also checks overlaps, equality with the literal palette, ties, probability gradients, singleton inputs, padded inputs, duplicate visual histories and a case where two individually weaker routes win together. The network has 1,516,966 trainable entries before accounting for the fixed camera and article reader.
