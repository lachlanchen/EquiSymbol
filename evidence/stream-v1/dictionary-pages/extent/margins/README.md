# How much of the printing survived the crop?

A correct location can cut a word in two. On the [five folds](../), moving the edges toward gaps in the ink raised the number of intact entries from **1,343 to 1,537 of 1,890** for the conditional detector. The detector and the word matcher made exactly the same decisions before and after the change. A missing reply counted as a failure.

For each typed query we kept the original choice of heading. We then compared its proposed box, padding fitted on calibration pages and an [edge rule](protocol.md) fitted on the same pages. The edge rule charges for movement away from the padded position and for cutting dark strokes. The crop contains the original pixels. A box counts as intact if it passes the earlier row and 50% overlap test, contains 98% or more of the indexed ink and gets at least 90% of its dark pixels from inside that index.

| Detector | Crop | Intact | Strict hits | Severed dark pixel pairs | Total area in pixels |
|---|---|---:|---:|---:|---:|
| One box | Original | 1,202 | 1,618 | 83,954 | 255,177,284 |
| One box | Fixed padding | 1,374 | 1,583 | 53,425 | 295,856,171 |
| One box | Ink edges | 1,448 | 1,599 | 239 | 281,741,214 |
| Conditional | Original | 1,343 | 1,600 | 52,267 | 257,229,041 |
| Conditional | Fixed padding | 1,520 | 1,604 | 21,450 | 299,491,250 |
| Conditional | Ink edges | 1,537 | 1,601 | 729 | 290,478,807 |

On the one-box detector the adaptive margins added 246 intact replies, but the lower limits for the change in strict hits were −2.73 and −1.26 percentage points by volume. Both missed the required −1 point.

The conditional detector gained 194 intact entries over its original boxes, 10.26 percentage points (95% interval 8.73 to 11.84), and 17 over padding, 0.90 points (0.22 to 1.58). The improvement came with a 12.9% increase in area over the original boxes. The strict lower limits were −0.87 points for roots and 0 for affixes. This detector passed the margin test. Its underlying location test [failed independently](../release.json). The live one-box model retains its original edges. A gain on a different detector does not establish that the live model would benefit.

The count of severed pairs is sensitive to specks and punctuation. Adjacent printed paragraphs can touch. The index may cover only the opening line of a definition. An intact crop therefore makes no guarantee about the completeness or meaning of the text.

[Chosen settings](choice.json) · [Results and page intervals](result.json) · [Independent pixel recount](recount.json)
