# Read a character from its earlier drawings

From two early drawings, a reader trained to predict how the later drawings would be read proposed the correct modern heading on 47 of 96 pages and 34 of another 48. A simple average of three optical channels scored 47 and 33 on the same pages. Learning from a shared history helped relative to shifted training targets, but we found no clear advantage over the average.

[Decision rule](protocol.md) · [Mathematical conditions](transfer.md) · [Source](../../../research/early_forms/) · [Recount](check.json)

## Learn a relation from complete series

An entry in either of two illustrated dictionaries often shows several forms in sequence. We took 348 other page images with at least four detected forms. We excluded both evaluation panels, earlier exclusions and whole-image duplicates. The first one or two drawings gave 696 training views. An earlier optical reader supplied a distribution over possible headings from 1,674 later drawings. No written heading from either panel supervised this fit.

The student learns 15 weights shared across 25,724 optical labels, including candidates outside these books. The optical models and the learned direction catalogue have their own training histories. Some character identities were familiar. The count of new weights excludes the cost of these models. The [fit](fit.json) minimizes cross entropy to the later distribution with a quadratic penalty. Shifting the later targets to the next page within each volume preserves their frequencies.

## What reached the model

Each trial starts at the original book page. The cut detector can fail, or pick the wrong part of a series. The student sees only the ordered pictures it receives. The test requires the first predicted character to equal the recorded heading. Located requires every requested box to have intersection over union of at least 0.5 with its reference. Joint requires both. Top five gives credit if any of the five suggestions matches.

| Panel / drawings | Pages | Received | Located | Exact | Joint | Top five |
|---|---:|---:|---:|---:|---:|---:|
| First / 1 | 96 | 93 | 91 | 41 | 40 | 56 |
| First / 2 | 96 | 93 | 91 | 47 | 46 | 67 |
| Replication / 1 | 48 | 48 | 45 | 29 | 26 | 33 |
| Replication / 2 | 48 | 48 | 45 | 34 | 31 | 41 |

The [first 96 openings](../book-history/) and [other 48](../history-inquiry/) were studied earlier. Each sample includes equal numbers from the two volumes. An opening counts once, including missing images. The recorded answers and locations are model-assisted readings without independent human verification.

Printed period labels describe the reference positions even if a cut missed. Position alone does not establish a date.

| Panel / position | Printed labels and counts |
|---|---|
| First / 1 | 甲骨文 72, 金文 20, 小篆 1, 战国文字 1, 瓦当文 1, 说文古文 1 |
| First / 2 | 金文 68, 小篆 23, 战国文字 2, 古陶文 1, 说文古文 1, 隶书 1 |
| Replication / 1 | 甲骨文 34, 金文 12, 石鼓文 1, 说文古文 1 |
| Replication / 2 | 金文 32, 小篆 15, 石鼓文 1 |

## Which information helped?

| Method | First, one | First, two | Replication, one | Replication, two |
|---|---:|---:|---:|---:|
| Fitted | 41/96 | 47/96 | 29/48 | 34/48 |
| Shift in training | 13/96 | 8/96 | 8/48 | 9/48 |
| Column | 3/96 | 5/96 | 1/48 | 6/48 |
| Directions | 37/96 | 44/96 | 24/48 | 31/48 |
| Equal weights | 40/96 | 47/96 | 27/48 | 33/48 |
| Other page | 0/96 | 0/96 | 0/48 | 0/48 |
| Whole column | 62/96 | 62/96 | 39/48 | 39/48 |

Column uses the older reader on the same early forms. Directions uses the historical image catalogue. Equal weights combines optical channels. Other page keeps the expected heading and shows early forms from another entry. Whole column gives the older optical reader the later drawings as well.

With two forms the student gained two and lost two against equal weighting on the first panel. The net gain on the second was one. In contrast, the older reader with access to all the drawings got 62 and 39 right. The apparent advantage of the older reader comes with a different amount of evidence.

## Paired estimates for two drawings

| Panel / drawings | Fitted against | Gains | Losses | Difference, points | 95% interval |
|---|---|---:|---:|---:|---:|
| First / 2 | Shift in training | 42 | 3 | 40.63 | [30.21, 51.04] |
| First / 2 | Column | 42 | 0 | 43.75 | [34.38, 53.13] |
| First / 2 | Directions | 5 | 2 | 3.13 | [-2.08, 8.33] |
| First / 2 | Equal weights | 2 | 2 | 0.00 | [-4.17, 4.17] |
| First / 2 | Other page | 47 | 0 | 48.96 | [38.54, 59.38] |
| First / 2 | Whole column | 0 | 15 | -15.63 | [-22.92, -8.33] |
| Replication / 2 | Shift in training | 29 | 4 | 52.08 | [33.33, 68.75] |
| Replication / 2 | Column | 28 | 0 | 58.33 | [43.75, 72.92] |
| Replication / 2 | Directions | 3 | 0 | 6.25 | [0.00, 14.58] |
| Replication / 2 | Equal weights | 1 | 0 | 2.08 | [0.00, 6.25] |
| Replication / 2 | Other page | 34 | 0 | 70.83 | [58.33, 83.33] |
| Replication / 2 | Whole column | 4 | 9 | -10.42 | [-25.00, 4.17] |

Resample openings 10,000 times within volume. Each interval concerns the difference in exact first readings with the fitted models fixed. See [all intervals, including the one-drawing trials](result.json).

The first positions on the two panels include 72 and 34 oracle-bone labels. Most second positions are labelled bronze. Recognition of a pair may depend heavily on the second drawing. The two training views were computed from one batch of two, slicing the first set of optical features for the one-form case. Test-time one-form recognition received only one drawing. A calculation in [the output notes](output.md) explains why the exact optical batch width matters for replay.

The fitter reached its limit of 80 iterations. Its regularized training objective was 3.471, against 10.069 with shifted targets. These figures measure agreement with a teacher on training pages. The teacher can be wrong.

The reader missed both majority requirements on the first panel for each length. Keep automatic suggestions off. The existing [historical drawing workflow](../reopened-answers/) can still preserve, reorder and reopen the original drawings. An entry’s documented heading is stronger evidence of identity than a guessed title.

## What the pixels show

Two winning blanks stayed in the ledger. One occurred in the column control and one under shifted training targets. Both were misses. The [replay](seal.json) found differences in the first sign distribution between batches of one and two on all 141 detected pairs. The largest absolute difference was 0.00000270. Using the actual input width reproduced all stored optical rows exactly. The largest discrepancy in the independent calculation of candidate probabilities was below 1.4 × 10⁻¹⁵.

## Reuse and timing

The reader reopened the inputs as isolated glyph streams. For the first form it also read the picture alone. The [packet audit](seal.json) verified 423 drawing positions across overlapping inputs, with 1,974 returned readings across 2,016 requests including all controls. The [run](write.json) records the original sources and counts without releasing private book material.

On one CPU thread, feature extraction took 114.02 s. The fitted rule took 107.22 s for 80 optimization steps. Starting from an available standalone stream, median and 95th percentile times in milliseconds were 32.16 and 43.73 for one drawing, 58.02 and 76.43 for two. Those calls omit reader setup and the original page cut.
