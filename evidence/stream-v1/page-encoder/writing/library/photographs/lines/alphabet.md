# Addressing a visual alphabet with eight small predictions

The canonical press has 28,533 visible entries. Add a space and there are
28,534 positions. Four digits in base 13 can address 28,561 positions. For
one concrete small head, use eight groups of 13 logits at a glyph center.
They have equal-size output alphabets. This imposes neither uniform language
frequencies nor equal probabilities on the classifier.

## Why six interpolations suffice

This is a [Reed–Solomon code](https://errorcorrectionzoo.org/c/reed_solomon).
Use the four digits of a position, least significant first, as coefficients
of a cubic over the field of integers modulo 13. Store its values at
1 through 8. Two distinct polynomials agree at no more than three points,
since their nonzero difference has degree at most three. Equality occurs,
for example with zero and the polynomial $(x-1)(x-2)(x-3)$. Thus the
minimum Hamming distance is five. The Euclidean distance between two
concatenations of unit one-hot vectors is the square root of twice their
Hamming distance. These distances vary. The eight groups give a fixed
radius and a guaranteed separation, without full simplex geometry.

Group consecutive points into four disjoint pairs. At most two substitutions
leave at least two pairs intact. The [decoder](../../../../../../../equisymbol/code.py)
tries all six choices of two pairs, interpolating a unique polynomial from
each four values. It checks every proposed word against all eight decisions
and accepts a position within the chosen alphabet only at distance at most
two. Two different words satisfying that test would be at distance at most
four from each other, a contradiction. Beyond the guarantee a decode
can be wrong even when the test succeeds. Always preserve the original ink.

With feature width 96, a dense affine head over the same 28,534 positions
has 2,767,798 parameters. The small head has 10,088. This ratio applies
only to that final linear map. Eight categorical predictions need not agree
with the exact mode over whole legal words. Searching all 28,534 words
for the best joint score would be a different computation.

## Checks and limits

The [independent evaluation](../../../../../../../research/line_eye/verify_code.py)
used Horner's rule on every word. The [receipt](symbols.json) records one
word of weight zero and respectively 672, 2,688, 10,176 and 15,024 of
weights five through eight. Each of the six interpolators independently
recovered all 28,561 indices. We tested all 4,129 patterns of weight zero,
one or two on the zero word. Linearity translates this guarantee to
117,928,369 index and error pairs in the full code space. That is a deduction,
not 117 million neural trials. As a counterexample, receiving
`6 0 6 4 0 0 0 0` from a transmission of the zero word leads to an
accepted index of 2,202. The first, third and fourth digits changed.

```python
from equisymbol.code import encode, decode

sent = encode(317)
received = sent.copy()
received[[0, 6]] = (received[[0, 6]] + 1) % 13
index, repairs = decode(received, size=28_534)
assert (int(index), int(repairs)) == (317, 2)
```

