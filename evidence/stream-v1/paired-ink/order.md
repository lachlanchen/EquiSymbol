# When the order of mention is evidence

The [question encoder](../../../equisymbol/visual_dialogue/caption_order.py) compares pairs of possible places in the request without forming a square matrix. Consider a request for an inscription and its label. Let the two distributions on letter positions be *d* and *c*. They are normalized separately. A tie contributes half to each order.

For a drawing at position *i*, the sum of compatible caption weights equals half the caption weight at *i* plus the total caption weight to its right. This gives an exhaustive expression *F* for the probability of mentioning the drawing first. Reading left to right instead, maintain a running total of drawing weight. Add the caption weight times the previous total plus half the contribution of the current pair. For any suffix and incoming total *p*, the result equals the sum of the pairs within the suffix plus *p* times the remaining caption weight. Setting *p* to zero gives the exhaustive value in linear work.

The probability of a reversal *r* matters as much as the relative locations. The difference between the probabilities of the two orders, conditional on requesting both units, is

> (1 − 2*r*)(2*F* − 1).

At *r* = ½ even perfect localization cannot decide the order. Changing both *r* and *F* to their complements preserves the output law. This symmetry motivates the separate reversal label during training. An attractive attention pattern on one question is insufficient evidence for the interpretation. We also ask questions with the same mentions in place and the opposite temporal connective.

For the page itself, consider two independent selections from the same distribution *p* over rows. They disagree with probability 1 − Σᵢ *p*ᵢ², strictly positive if any mass lies strictly between zero and one. Selecting once and reusing the address removes that source of error. A wrong address can then give two perfectly consistent mistakes. The [evaluation](protocol.md) requires the right locations and the delivered images or spelling.

The [Lean source](../../../research/formal/CaptionOrder.lean) proves the exact scan, normalization, reversal and row agreement claims. [Thirteen results](proof.json) were checked using Lean 4.12. A [separate calculation](../../../research/paired_ink/seal.py) compares the actual saved probabilities against a quadratic sum in double precision before scoring. The theory neither locates ink in a scan nor establishes that the learned output distribution is calibrated.
