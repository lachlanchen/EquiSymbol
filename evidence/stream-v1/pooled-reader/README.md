# Learning which neighboring marks belong together

[Study design](protocol.md) · [Inputs and teachers](preparation.md) · [Costs and restoration](training.md) · [Five checkpoints and working example](../../../models/glyph-stream/pooled-reader/)

The reader uses one set of learned shares to group neighboring glyphs, predict the local context of missing marks and address an answer on the original page. A small network can then work on a stream at a quarter of the original resolution without forcing the reply to start or end exactly at a group boundary. The [decomposition of the prediction cost](learning.md) distinguishes the variation inside a group from the network's error at predicting its center. [The implementation](../../../equisymbol/pooled_reader.py) preserves the original canvas.

During training, predicting the correct context with learned groups reduced the variation term from 0.298 to 0.213 relative to fixed grouping. The question is whether that change helps the reader. **The proposed objective and grouping rule both failed their reading tests.** Against the 40,566,178-weight Pages reader, the 382,551-weight Aligned model gained 2.42 points in the three-collection mean, yet lost 10.44 points on English. Its improvement on DRCD does not transfer to Chinese MLQA. None of the four small readers met the requirement of comparable performance on every collection.

The variable named *aligned* below uses intact targets. *Blocked* removes the gradient of the auxiliary objective. *Offset* moves each target by half its field. *Fixed* learns with intact targets but holds the pooling geometry fixed. The other answers were recorded earlier in the [compact prediction](../answer-prediction/) and [parallel reader](../page-encoder/glance/parallel/) comparisons. One visual checkpoint trained before the question stage initializes all four readers. The large language model supplies training targets only.

## Evidence from supplied glyphs

[All scores](result.json) · [Verified outputs](verified.json) · [Question outcomes](grades.jsonl.gz) · [Timing on one CPU core](time/cpu.json) · [Timing on one GPU](time/cuda.json)

All readers selected continuous spans from the original glyph stream. Each primary column counts exact intervals. The mean gives equal weight to each collection. The last two columns show aligned minus that row in percentage points with 95% intervals from 10,000 paired draws by article. These are the three primary panels from earlier experiments. Secondary views and overlapping subsets are reported separately.

| Reader | English MLQA /498 | Chinese MLQA /705 | DRCD development /606 | Mean % | Difference | Interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blocked | 189 | 72 | 323 | 33.82 | -1.74 | [-3.66, 0.22] |
| aligned | 199 | 63 | 287 | 32.09 | — | — |
| offset | 199 | 61 | 295 | 32.43 | -0.35 | [-2.25, 1.60] |
| fixed | 221 | 67 | 280 | 33.36 | -1.28 | [-3.20, 0.68] |
| predict | 194 | 66 | 323 | 33.87 | -1.79 | [-3.74, 0.13] |
| direct | 185 | 74 | 280 | 31.28 | 0.80 | [-1.26, 2.91] |
| displaced | 197 | 71 | 280 | 31.94 | 0.14 | [-1.89, 2.15] |
| more | 149 | 52 | 258 | 26.62 | 5.46 | [3.31, 7.59] |
| together | 154 | 41 | 244 | 25.67 | 6.42 | [4.32, 8.53] |
| pages | 251 | 65 | 178 | 29.66 | 2.42 | [0.23, 4.69] |

Erasing the question while retaining its position left 14, 16, 17 correct, respectively, for aligned. The paired differences against Pages were -10.44 [-14.86, -6.02], -0.28 [-2.84, 2.27], 17.99 [13.78, 22.40] percentage points. A gain on one language or writing system can conceal a loss on another in the average.

## Time to return the selected glyphs

Each reader saw 48 questions in each of three alternating passes on each device. The median gives milliseconds per question. Speedup divides the Pages total by the row total on that device. Agreement counts the original reply reproduced in 288 timed calls across devices. These times start from visual streams with boundaries and exclude weight loading. An automatic page camera adds parameters and time.

| Reader | Weights | CPU ms | CPU speedup | GPU ms | GPU speedup | Agreement /288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blocked | 382,551 | 8.99 | 64.98 | 7.23 | 3.47 | 288 |
| aligned | 382,551 | 9.12 | 64.03 | 7.35 | 3.45 | 288 |
| offset | 382,551 | 9.00 | 63.86 | 7.38 | 3.42 | 288 |
| fixed | 382,551 | 8.95 | 64.91 | 7.47 | 3.26 | 288 |
| more | 381,666 | 7.44 | 78.59 | 5.83 | 4.15 | 288 |
| pages | 40,566,178 | 605.17 | 1.00 | 25.98 | 1.00 | 288 |

We checked 862,512,348 legal answer addresses across 27,008 model calls. None had a tie at the highest score. A separate recount matched interval hits in all 17 reported panels and all 238 paired gain and loss counts, including overlapping views. The recorded request addresses, totals, medians and agreement counts were also checked for all 1,728 timed calls. The [original prediction record](freeze.json) preceded grading. Differences between drawings and selected source ink matter here. All four readers lost accuracy on [restoring covered pictures](training.md#can-the-readers-still-draw-missing-glyphs). They can still select a precise region from a visible page.

The measured speedup for Aligned was 64.03 times on the CPU and 3.45 times on the RTX 4090 D. These are real time ratios for one implementation and an already segmented visual input. The 106.04-fold weight ratio misses the quality criterion on English. It also excludes the separate camera that identifies positions on a complete page.

## When the reader must locate its own marks

[Passages and camera](transfer.md) · [Sealed predictions](transfer/freeze.json) · [Assessment](transfer/result.json) · [GPU costs](transfer/cost.json)

The same 256 passages appear in the earlier question experiments. Two questions concern each passage. Each of the four collections contributes 128 questions. The first numeric column uses supplied glyph boundaries. The four middle columns use uncut rendered pages, as do the last three. A hit requires all and only the visible marks in a reference span. The stricter count includes whitespace. The final column counts pages with both questions correct. Missing and unusable outputs remain in the denominator.

| Reader | Separated /512 | English news | English reviews | Chinese news | Chinese reviews | Page /512 | With spaces /512 | Both /256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 117 | 27 | 18 | 6 | 1 | 52 | 35 | 6 |
| blocked | 121 | 28 | 13 | 4 | 0 | 45 | 34 | 4 |
| offset | 121 | 22 | 11 | 2 | 0 | 35 | 22 | 3 |
| fixed | 107 | 28 | 13 | 4 | 2 | 47 | 33 | 4 |
| aligned-raw | — | 0 | 4 | 2 | 1 | 7 | 7 | 0 |
| aligned-swapped | — | 20 | 11 | 2 | 1 | 34 | 25 | 3 |
| aligned-erased | 12 | 1 | 0 | 1 | 1 | 3 | 3 | 0 |
| anchor | — | 17 | 10 | 0 | 2 | 29 | 22 | 2 |
| predict | 101 | 45 | 27 | 11 | 5 | 88 | 73 | 12 |
| pages | 151 | 72 | 51 | 12 | 5 | 140 | 126 | 31 |

The [question camera](../answer-prediction/anchors/) detects marks on the uncut page. Aligned-raw disables its links to the glyphs in the question. Aligned-swapped links to the other question on the same page while the answering model still receives the original question. Aligned-erased removes the question for both stages. Anchor uses the same camera with the previous Predict model. Predict and Pages use the earlier line reader.

Correct links helped. Aligned gained 8.79 percentage points [6.45, 11.13] over raw and 3.52 points [1.76, 5.47] over swapped. The latter comparison had 21 gains and three losses. It detects useful information in physical identity across question and page. Even with that information, Aligned trailed Predict with the line reader by 7.03 points [−10.55, −3.52] and Pages by 17.19 points [−21.09, −13.09]. The average gain over Offset did not extend to a clear gain over Blocked, so the prediction criterion failed here too.

Of 117 questions answered correctly by Aligned from the separate glyphs, only 31 remained correct on the page. Another 21 went the other way. Predict with the earlier line reader preserved 83 of its 101 successes. This comparison changes both the reader and the camera. It motivates learning the mark representation from the underlying **page images** while protecting the direct visual answer. There is no basis for deploying Aligned as a general replacement.

The whole-page routes contain 401,421 and 40,813,398 parameters including their respective cameras, a ratio of 101.67. Over three passes of 64 original requests, the compact route took 6.783 seconds on the RTX 4090 D against 9.075 seconds for Pages and 7.308 seconds for Predict. All three returned an answer on every timed call. The time ratio against Pages is 1.34. The raw image and supplied glyph results measure different operations. A separate pass over the private grade and timing records reproduced all 14,848 source, condition and control outcomes used in the aggregate comparison and all 576 timed calls. No private pages or answers accompany the release.
