# Two questions about the same document

The spatial scan reader answered **both questions correctly on 63 of 371 disjoint pairs**. The flat reader did so on 47. Depth and training data matched. The difference was 4.31 percentage points [1.08, 7.55], with 27 gains and 11 losses. Aligned reached 74, between the two controls for earlier training, Direct (71) and Next (79). Erasing the question gave Aligned no successful pairs. This comparison supports using two-dimensional positions. It leaves the advantage of hidden-word prediction unresolved.

[Design](protocol.md) · [Selection](sources.json) · [Results](result.json) · [Independent scoring](../../../research/two_fields/check.py)

One question about a scan may happen to ask for a prominent phrase. We kept two questions on the same uncut page in a document. The selection used only the page addresses, questions and their pictures. We set aside a pair after the freeze when its two lists of accepted replies shared a normalized wording. The same page could then give a correct answer twice without distinguishing the questions. We made no replacement.

| Population | First pairs | Shared answer | Evaluated | Both available to the scan camera |
| --- | ---: | ---: | ---: | ---: |
| Disjoint | 379 | 8 | 371 | 191 |
| Overlapping | 483 | 12 | 471 | 283 |

Disjoint excludes matches to training material by source ID or image. Availability uses the known answers to search the allowed intervals of the scan camera. An automatically chosen line camera could have a different vocabulary.

| Reader | Both / 371 | One | Same | Reversed | Both / 471 | One | Same | Reversed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 9 | 70 | 34 | 1 | 13 | 86 | 39 | 0 |
| Flat | 47 | 154 | 21 | 0 | 61 | 181 | 35 | 0 |
| Spatial | 63 | 147 | 28 | 0 | 83 | 198 | 43 | 0 |
| Spatial without question | 0 | 21 | 210 | 1 | 0 | 52 | 261 | 0 |
| Direct | 71 | 151 | 19 | 0 | 90 | 178 | 32 | 0 |
| Next | 79 | 137 | 19 | 0 | 80 | 198 | 36 | 0 |
| Aligned | 74 | 151 | 27 | 0 | 84 | 194 | 21 | 0 |
| Aligned without question | 0 | 16 | 129 | 0 | 0 | 27 | 152 | 0 |

The first four counts refer to disjoint documents. Both and One count exact normalized answers. Same means the two nonempty answers were identical and can include a pair with one hit. Reversed requires two answers that would both be correct if exchanged.

| Difference on both answers | Disjoint, points [95% interval] | Gains / losses | Overlapping, points [95% interval] |
| --- | ---: | ---: | ---: |
| Aligned minus Direct | 0.81 [-2.16, 3.77] | 18 / 15 | -1.27 [-4.25, 1.70] |
| Aligned minus Erased | 19.95 [15.90, 23.99] | 74 / 0 | 17.83 [14.44, 21.44] |
| Aligned minus Next | -1.35 [-4.31, 1.62] | 13 / 18 | 0.85 [-1.91, 3.61] |
| Aligned minus Other | 19.95 [15.90, 23.99] | 74 / 0 | 17.83 [14.44, 21.44] |
| Aligned minus Spatial | 2.96 [-0.27, 6.20] | 25 / 14 | 0.21 [-2.97, 3.18] |
| Spatial minus Erase | 16.98 [13.21, 21.02] | 63 / 0 | 17.62 [14.23, 21.23] |
| Spatial minus Exchange | 16.98 [13.21, 21.02] | 63 / 0 | 17.62 [14.23, 21.23] |
| Spatial minus Flat | 4.31 [1.08, 7.55] | 27 / 11 | 4.67 [1.91, 7.64] |
| Spatial minus Original | 14.56 [10.78, 18.60] | 57 / 3 | 14.86 [11.46, 18.26] |

The disjoint comparison required at least 64 eligible pairs and positive lower limits against both Direct and Next for transfer, and against Flat for geometry. The transfer criterion failed. The geometry criterion passed. Intervals use 10,000 resamples of pairs. All 53,490 individual responses from the [scan study](../document-reading/) and [shared reader](../one-field/) were checked before pairing. No model was fitted or called for this comparison.

### Reconstruction note

The first verification stopped when it expected a page address in a compact grade record. [The address check](https://github.com/lachlanchen/EquiSymbol/commit/23b493bd) now requires the page and donor on the separately authenticated emission. It also checks row numbers and question IDs across all three records, and the document and overlap flag against the original request. It then recomputes each reply grade. The final totals use the same frozen answers and pairing rule.
