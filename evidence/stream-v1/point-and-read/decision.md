# How much evidence do two decisions share?

Suppose the question is “Draw 明 in seal and then bronze.” To return the pictures, a reader must find the strokes of 明 and read the order in which the forms were named. A tilted photograph can spoil both. Multiplying two probabilities assumes independence that the camera does not supply.

The reader works in two coordinates. It unrolls printed lines onto a horizontal strip for the network. Each line keeps its inverse change of coordinates. A point predicted on the strip can address the original greyscale question at its reading scale. This lets the network learn **where to look** without fitting a separate output coordinate to every character.

## Partial inspection

Let $q_i$ be the softmax mass at site $i$. Each site predicts an offset. Matching the resulting crop to the printed alphabet gives a title or no title. For a proposed heading $h$ put

$$u_h = \sum_{\text{inspected }i:\,\text{read}(i)=h}q_i.$$

The events are disjoint even when the image windows overlap. Therefore $u_h$ is a lower bound on the full mass for $h$. We inspect sites by decreasing weight, at most four. A second view can help simply by reading the same title as the first. The caption side sums the [full alignment mass](../named-drawings/theory.md) $v_s$ for list $s$. An ignored list or unseen point still consumes its original share of probability.

For any joint distribution with the two stated marginal laws,

$$P(H=h,S=s)\ge \max(0,u_h+v_s-1).$$

Thus $u_h+v_s>3/2$ forces the pair to have a strict majority. The two optical outputs determine a single quotation when each requested name has a unique row. A failed address or empty list yields no drawing. If $r$ is all uninspected point mass and $u_h+v_s+r\le 3/2$, inspecting further points cannot certify that combination.

## Why use a sum?

For complete marginals $u,v$ take $a=\max(0,u+v-1)$. The four joint outcomes “both”, “heading alone”, “list alone” and “neither” can have masses $a,u-a,v-a,1-u-v+a$. They are nonnegative and sum to one. This construction attains the lower bound. If $u=v=0.72$, a product would give 0.5184 but the joint mass may be just 0.44. The majority rule demands enough information to cover this case.

[Lean 4.12](../../../research/formal/PointAndRead.lean) proves the finite probability identities, partial inspection, strict uniqueness, sharpness and remaining-mass limit. [Eight axiom checks](proof.json) and [numerical tests](../../../tests/test_point_and_read.py) accompany it. Inference adds a small numerical tolerance at the strict threshold. The proof assumes exact arithmetic. It supplies neither calibration nor an accuracy guarantee against a human reading.

The seven equidistant coordinates for caption symbols and the blank come from the preceding [named-form reader](../../../models/glyph-stream/named-drawings/). Point prediction adds three outputs to a map of width 96, or 291 fitted scalars. Character inventory growth increases the printed search index and possibly search time. It leaves the convolutional network's size unchanged.
