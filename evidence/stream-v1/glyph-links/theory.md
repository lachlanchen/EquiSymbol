# How to link two strips without naming either one

[Experiment](protocol.md) · [Algorithm](../../../equisymbol/glyph_links.py) · [Training index](training.json) · [Lean source](../../../research/formal/PicturedRecurrence.lean) · [Kernel check](axioms.json)

The question may repeat part of a label beside a drawing. The label could also be an unfamiliar sequence of marks. We want each occurrence to receive information about the others. The order of the marks matters.

## Which strips are equal?

Start with exact equivalence classes of rectangles within a request. Equality includes dimensions. In the first column store a label for each single mark. In the next column concatenate the labels for adjacent halves, then give equal pairs equal labels and different pairs different labels. Double the width three times.

The capacity is 4,096 marks. With zero-based ranks of the two halves, each below 4,096, the integer $4096a+b$ distinguishes every possible ordered pair and fits in 24 bits. After each sort we renumber before doubling again. Two width-eight windows have the same resulting number if and only if they agree at all eight positions. This argument covers overlaps. Any injective relabelling preserves the set of occurrences of each strip. The proofs of doubling and invariance assume exact ranks and a correct sort. The executable compares endpoints at all scales against a separate dictionary of raw slices.

For an endpoint, keep the earliest preceding and latest following matches, omitting either when absent. At most eight other locations can then contribute, independent of the total number of repetitions. Endpoints require 16 bytes per mark as signed 16-bit integers. The graph is sparse even for a constant page. The first and last occurrences may not be the most useful ones.

## A test of order

Suppose two labels on the page have their last occurrences at positions $a$ and $b$ inside the question, with $a<b$. Linked includes the normalized coordinates $a/d$ and $b/d$ in the messages to the two labels, where $d$ is the length of the request minus one. If each coordinate changes by at most $e$, their order survives whenever $2ed<b-a$. Presence flags alone cannot supply opposite signed decisions at an otherwise identical receiver. Subsequent attention still sees the rest of the page in both models. The proof establishes that a local signal is available. It makes no assumption that learned attention uses the signal, that other repetitions are absent or that the training precision distinguishes adjacent positions.

## Size and checks

The 129,440 training inputs contain 59,966,875 marks. Each count below is the number of endpoints receiving a link in the given direction. The two counts agree because a class of size $k$ contributes $k-1$ of each kind.

| Width | From earlier | From later |
|---:|---:|---:|
| 1 | 49,847,285 | 49,847,285 |
| 2 | 31,151,935 | 31,151,935 |
| 4 | 12,361,975 | 12,361,975 |
| 8 | 4,832,214 | 4,832,214 |

The 959,470,128-byte training archive includes its header. A single core built the index and checked 769 complete inputs including the longest in 29.12 seconds. The serving path constructs links only from the supplied page. Each message contains 16 projected local features, eight positional coordinates and a presence flag. This increases the writer from 1,516,966 to 1,561,254 parameters before accounting for the camera and the library. When initialized to a zero update, both alternatives reproduced the original loss for the 19,543 source marks in the first scheduled batch. The two update matrices had nonzero gradients. This preliminary check retained no weights.

Reproduce the eleven kernel checks in the [shared Lean 4.12 environment](../../../research/check_stream_theory.py) with the following command.

```sh
python -m research.check_stream_theory PicturedRecurrence
```
