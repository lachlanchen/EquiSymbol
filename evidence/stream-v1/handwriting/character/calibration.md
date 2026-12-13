# Which part of a learned character vector is useful?

Training on the first 32, 64 and 128 coordinates together preserves much
of the information in the shorter vectors. Cutting a conventional
128-dimensional representation down to 32 afterwards loses substantially
more. On the two calibration sets the [predeclared rule](plan.md)
still selects **128 coordinates**.

|Supervision|Dimensions in use|Handwritten, 2,292|Long Cang, 6,763|Parameters after slicing|
|---|---:|---:|---:|---:|
|Full length|32|399|2,284|2,297,326|
|Full length|64|1,044|5,719|3,132,846|
|Full length|128|1,484|6,468|4,803,886|
|Nested|32|1,317|5,829|2,297,326|
|Nested|64|1,473|6,271|3,132,846|
|Nested|128|1,525|6,436|4,803,886|

Accuracy on an unused font is the limiting factor for compression. The
nested 64-coordinate model falls 197 answers behind full-length direct
training on this font, a loss of 2.91 percentage points. The limit was
1.5 points on **each** source. The 128-coordinate export has 3,194,368
parameters for 24,956 character prototypes. Its checkpoint and character
names occupy 19,472,008 bytes. The original orthogonal implementation
also prepares a 67,108,864-byte matrix in working memory.

## Data and selection

Both trials start from the same tensors. Each of the
[488,508 source images](materials.md) appears at least 16 times.
A trial takes 49,152 optimizer steps with 22,020,096 named exposures
and 3,145,728 multi-mark examples. The single 4090 D used 556.0 s and
590 s for the [direct](direct.json) and [nested](nested.json) objectives.
Peak allocations were 2,006,292,480 and 2,147,804,160 bytes. These are
two full trainings with matched order and one seed.

The [calibrated export](selection.json) permits a text suggestion when
the estimated single-mark probability times the largest character
probability is at least 0.60 and the detector predicts a single mark.
It makes 1,055 suggestions with 950 correct on handwriting and 5,141
with 5,066 correct on the unused font. Neither of two sets of 1,024
constructed groups received a single-character suggestion. These sets
helped choose the rule. They cannot establish a precision floor on new
styles. Keep the original shape on uncertain and accepted readings alike.

[Source licenses and scope](sources.md) · [Training order](order.json)
· [Input recount](verification.json) · [Transfer inventory](../transfer/preparation.md)
