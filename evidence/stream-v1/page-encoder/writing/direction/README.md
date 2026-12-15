# Reading the interior of a copied strip

When the visual writer copied a run of glyphs, it remembered the endpoints, length and mean ink. Rearranging the interior left that memory unchanged. A change in the weights of the mean restored sensitivity to reading order. It gave little improvement in complete answers. The original writer retains the uniform mean.

## How much order can one extra moment recover?

The [two alternatives](design.md) weight the last or first glyphs more heavily. For slope $s$ and length $n$ the weight of glyph $i$, counted from zero, is

$$
w_i=\frac{4n+s(2i+1-n)}{4n^2}.
$$

For an interior transposition the change at a pixel is $(w_i-w_j)(x_j-x_i)$. Any swap of two different marks changes at least one coordinate in exact arithmetic when $s$ is nonzero. The [proof](../../../../../research/formal/StreamStripOrder.lean) also gives a counterexample to full order recovery. With endpoints fixed, the interior values 0, 3, 0, 1 and 1, 0, 3, 0 have the same sum and first moment. Finite precision can hide still more changes. [Tests](../../../../../tests/test_stream_strip_order.py) include this collision, rounding and the longest accepted interval. The [runtime](../../../../../radial/stream_strip_order.py) uses ordinary and position-weighted prefix sums. It adds no trained weights.

On [44 stored histories](replay.json) we reversed an interior and recomputed the next distribution with each summary. The uniform model detected none. Both alternatives changed the recorded summary and action probabilities 44 times. Neither changed the next action type. Emitted pixel values changed in 38 and 39 cases for the late and early emphasis, respectively. These measurements use the same histories from the [previous replay](../replay/).

## Independent generation

We ran all three rules on the same earlier 256 character families. Four requests per family specified historical stages in two orders and two languages. The score requires a correct head, pronunciation, both authentic drawings in order and a valid, naturally ended response. The last column requires success on all three layouts for the same request.

| Interior weights | Original | Captions and forms reversed | Drawings replaced | All three |
| --- | ---: | ---: | ---: | ---: |
| [Uniform](uniform/freeze.json) | 572 | 568 | 574 | 552 |
| [Earlier emphasis](first/freeze.json) | 572 | 568 | 575 | 552 |
| [Later emphasis](last/freeze.json) | 573 | 568 | 575 | 554 |
| Requests | 1,024 | 1,024 | 1,024 | 1,024 |

The [recount](recount.json) matched all 3,072 complete original records with the uniform replay. Every trajectory contained an eligible strip and a later action. All three runs ended naturally in all cases. Both slopes changed the output ink on every case. Only 27 and 20 replies changed the intervals copied, for early and late emphasis respectively.

Late emphasis on the original layout improved English from 333 to 334 of 512 and left Chinese at 239 of 512. It returned 630 correct names, 1,012 pronunciations and 942 correct drawing pairs. Across layouts, the two gains over each control give +0.20 percentage points, with a paired family 95% interval of 0.00 to 0.59. The [registered comparison](result.json) required a strictly positive lower bound. These previously used articles diagnose a frozen model trained with a uniform mean. Training another model with directional feedback remains a different question.
