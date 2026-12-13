# Reading historical calligraphy without discarding the image

A classifier trained on 488,508 examples kept 3,252 of 7,014 first
choices correct on the eligible HCSU images (46.4%). The previous
camera got 1,170 (16.7%). The improvement comes with a large error
rate. **Show the letters as suggestions beside the original.** The
original RGBA and its dimensions survived all 7,020 transfers, even
when every proposed reading was wrong.

The [source inventory](../preparation.md) specifies the two collections,
their use terms and the six exclusions. In the table, one prediction must
equal the publisher's character, without merging variants. The first
choice is counted even when confidence is low. Top five means the
character occurred among five candidates. The two collections share 29
hands. Treat these as two related tests.

| Result | Bei, 3,235 | Tie, 3,779 |
|---|---:|---:|
| Earlier camera | 548 | 622 |
| Earlier unthresholded sign reader | 511 | 569 |
| Separate 128-coordinate training | 1,390 | 1,850 |
| Nested, 32 coordinates | 1,246 | 1,667 |
| Nested, 64 coordinates | 1,339 | 1,810 |
| Nested, 128 coordinates, selected | 1,384 | 1,868 |
| Selected, top five | 2,057 | 2,548 |
| Same classifier on an exchanged image | 6 | 5 |
| Accepted above threshold, correct / issued | 955 / 1,610 | 1,249 / 1,717 |

## Differences between writing styles

Against the camera, the 95% paired intervals for the first choice were
+21.61 to +29.99 points on Bei and +29.57 to +36.35 on Tie, resampling
hands. Resampling target characters gave +23.89 to +27.84 and +31.21 to
+34.73. Both sets of intervals were positive against the old sign reader
and exchanged images as well. These are pairs of source images at one
training seed. Neither study isolates the effect of adding data from the
effect of changing the model.

The width comparison gave a different result. The [registered
calibration](../../character/calibration.md) selected 128 coordinates.
On this transfer test the selected and separately trained full-length
reader differed by −6 and +18 correct answers. Both paired estimates
in each collection included zero. The experiment supports neither a
parameter saving at the required accuracy nor a benefit over direct
training at full width.

On the full, unfiltered files the selected reader got 1,384 of 3,240
and 1,868 of 3,780. In regular script it got 644 of 1,260 and 439 of 630,
in cursive 223 of 540 and 392 of 1,170. It had no possible correct name
for 30 and 37 image records. The [full results](result.json) also give
running, clerical and seal script scores and counts by image condition.
The camera's two comparable style labels matched 295 of 540 and 327
of 630 eligible images. Character and style are separate outcomes.

## Does the name change in an equidistant code?

For each normalized vector the [reader](../../../../../radial/stream_brush.py)
projects its scores through a balanced Walsh field with a redundant
negative half and decodes before ranking. The registered comparisons
found zero winner changes against both ordinary precision and double
precision linear scoring. The largest absolute score discrepancy in
double precision was 2.14 × 10⁻¹⁴ or less. Four fixed address tests
corrected 63 sign errors and rejected 64. A change of coordinates gives
a convenient interface for intervention. It provides no additional
evidence about the true character.

The [original reply commitments](freeze.json) precede grading.
A [second program](../../../../../research/recount_stream_brush.py)
[rechecked](verification.json) the exact responses, top five lists,
acceptance flags, 28 reported strata and 24 intervals from the individual
records, grouping once by writer and once by character. Images and
labels remain local. The [HCSU release](https://huggingface.co/datasets/Tongji209/HCSU/tree/77b5185a2b1405beea27ba1bc424b06787241bd8)
by Yao, Liu and Ye was used solely for noncommercial research evaluation.
See the [dataset paper](https://doi.org/10.1007/978-3-032-37461-5_5) and
[license](https://creativecommons.org/licenses/by-nc/4.0/).
