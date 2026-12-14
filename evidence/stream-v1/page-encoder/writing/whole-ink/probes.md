# How much physical ambiguity remains in the writing set?

The [whole-picture proposal](design.md) scores marks that can be drawn from a fixed set. It can also lift unseen marks from the request. Its drawing alphabet includes 34,840 typed forms from the existing writer and 3,111 additional codes with training exposures.

The [first full layer](counts.json) contained 8,396,580 requests and 634,132,504 actions. Of these, 564,935,430 called for a drawing, with 24,700 distinct target labels. Reconstructing the target raster of each label yielded this [image inventory](atlas.json).

| Quantity | Count |
|---|---:|
| Label entries in the bank | 37,951 |
| Distinct 16 × 16 byte pictures | 37,729 |
| Pictures with one label | 37,515 |
| Pictures with two or more labels | 214 |
| Pictures with no drawing exposure in this layer | 13,244 |
| Drawing actions with an ambiguous picture | 139,618,177 |
| Drawing actions in the first 64 pictures by frequency | 455,308,875 |

Only 0.57% of distinct pictures have competing labels, yet 24.7% of drawing exposures hit one of them. A transcription that sees only the current mark has no evidence to separate those alternatives. A reader with context may do better. The drawing head needs 50,688 weights, taking the complete trainable model to 544,774. The 9,658,624 raw picture bytes are a separate cost. The [neutral prior](geometry.md) gives each picture the same initial mass despite the unequal fan-out of 64 direct choices, 147 full groups and one group of only 33.

With the complete model, the [one-card](probe-1.json) and [two-card](probe-2.json) trials gave gradients agreeing to 5.97 × 10⁻⁸ relative error. Both recreated all 8,026 supervised drawing images in their first batch. For each of the two lanes, 32 states and one all-zero state were evaluated before and after 425 disposable steps. Pruned and exhaustive maxima and their log probabilities agreed throughout. With equal scores the search visited every group. The dual-card probe took 39.6–46.2 ms per update across the five stage samples. None of those steps is retained. Model selection and free replies have separate tests.
