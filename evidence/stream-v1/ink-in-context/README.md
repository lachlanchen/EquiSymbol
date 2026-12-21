# Reading a role and returning a drawing

[Design](protocol.md) · [Pages](printing.md) · [Methods](method.md) · [Scores](result.json) · [Independent calculation](recount.json) · [Actual output pixels](specimens/) · [Loss geometry](geometry.md) · [Lean proofs](bound.md) · [Five-order comparison](distances.json)

A reader can decide **where** to look without seeing **what** the chosen ink depicts. We hid each unusual mark behind the same empty frame during the decision and kept a pointer to its original pixels. On 128 English pages with four marks the new reader returned the requested pair in both arrangements on **89**. The transferred reader managed **70**. On 82 Chinese pages the corresponding counts were **33 and 31**. The effect did not generalise across the required tests.

## What the model had to do

Take a passage and replace each answer phrase by a drawing. Ask two questions, one at a time. Exchange those two drawings, leave everything else in place, and ask both questions again. Each response must reproduce the requested original cut in the right location. A page passes only when all four answers are exact. A reader can quote unfamiliar ink without translating it or recognising its script.

The detector learned from 10,403 cursive drawings in 3,472 English and Chinese training paragraphs. At inference it takes the full upright page. It returns candidate cuts without knowing their number. A frozen [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) prefix through language layer 18 supplies the visual and question features. The output is a glyph packet from the selected cut. Every one of the 2,376 Predict replies carried a mark with no supplied spelling.

The two-mark group reuses 128 passages, each in two typefaces, with 256 original drawings from book layouts. The four-mark group uses one print per passage, adding two stationary distractors to each pair. Its 338 passages carry 1,352 distinct [Kuzushiji-49](https://codh.rois.ac.jp/kmnist/index.html.en) test images. The questions and ordinary passages had been studied earlier. The four-way replacements are new. Neither panel measures unseen real-world manuscript reading.

| Page | Prints tested | All required cuts | Predict | Transfer | Place | Appearance | Ordinary | Reversed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Two, English | 128 | 122 | 88 | 97 | 94 | 79 | 82 | 4 |
| Two, Chinese | 128 | 122 | 55 | 59 | 55 | 39 | 49 | 5 |
| Four, English | 128 | 127 | 89 | 70 | 87 | 74 | 66 | 3 |
| Four, Chinese | 82 | 81 | 33 | 31 | 39 | 29 | 31 | 0 |
| Four, Spanish | 64 | 63 | 30 | 25 | 26 | 23 | 23 | 0 |
| Four, German | 64 | 63 | 29 | 23 | 30 | 19 | 21 | 0 |

Predict estimates the state of the missing printed answer. Transfer uses the earlier projection learned on ordinary print, with the new detector and frames. Place learns the correct address by cross entropy. Appearance applies Predict while showing the drawings, and Ordinary applies the transferred projection with the drawings visible. Reversed checks Predict against the opposite question assignments on each page. The model never sees the two questions together.

On the historical pages [Contract](../mark-transport/) had passed 9/256 and the [improved camera](../visual-boundaries/) 95/256. In this study Predict passed 143 and Transfer 156. These comparisons span changes in model, training and detector. Only comparisons using the shared new reader isolate the decision rule. No gains on these reused pages count as independent confirmation.

## What failed

The detector provided all necessary cuts on 244/256 historical prints and 334/338 four-mark pages. It proposed no mark on the 594 unedited controls. The English and Chinese two-mark cases passing both typefaces under Predict numbered 38/64 and 25/64. On four-mark pages Predict made 992 correct selections in 1,352 individual requests. It chose 196 distractors and the other question’s answer 164 times. It passed all four on 181 pages. Of the 157 failures, **153 had all four cuts available**. The main loss was in using the question to choose among available marks.

[Page 257](specimens/) gives a warning. Both questions got a different drawing after the exchange. Both chose the second position every time. An output that follows a pixel change can still ignore the change of question. The [preselected cases](specimens.md) retain first successes, errors with all alternatives present, gains and losses.

### Paired 95% intervals in percentage points

Each entry gives Predict minus the column comparator. Resample whole paragraphs 10,000 times within each language and panel, retaining both historical typefaces together. The four-mark languages can share articles, so their intervals are separate.

| Page | Transfer | Place | Appearance | Reversed |
|---|---:|---:|---:|---:|
| Two, English | [−16.4, 2.3] | [−10.2, 0.0] | [0.0, 14.8] | [53.1, 77.3] |
| Two, Chinese | [−13.3, 7.0] | [−7.0, 7.0] | [3.9, 21.9] | [25.8, 52.3] |
| Four, English | [7.0, 22.7] | [−3.1, 6.3] | [4.7, 18.8] | [57.8, 75.8] |
| Four, Chinese | [−9.8, 14.6] | [−14.6, 0.0] | [−4.9, 14.6] | [29.3, 50.0] |
| Four, Spanish | [−4.7, 20.3] | [−3.1, 15.6] | [0.0, 21.9] | [34.4, 59.4] |
| Four, German | [−3.1, 21.9] | [−4.7, 0.0] | [4.7, 26.6] | [32.8, 57.8] |

Only the reversed-question comparison met its criterion on all four required groups. English four-mark pages had 24 gains and five losses against Transfer. Chinese had 15 gains and 13 losses. The advantage of learning with the intact words, the advantage over address supervision, and the advantage of hiding the drawing all failed their respective requirements. The experimental reader remains separate from the default.

## Does predicting a missing representation help?

For a squared representation loss the [distance identity](bound.md) is exact. With only two slots the loss is the quadratic probability score multiplied by one page-dependent distance. Relabelling the two target representations leaves the loss unchanged. To test whether **which** distances belong to **which** words matters with more slots, we used five matched training orders. Rotate preserves distances but shifts their association. Scale keeps just the mean separation. Equi gives all slot pairs the same separation and needs no intact target vectors in the new update. All five start from an earlier trained projection.

| Page | Predict | Place | Rotate | Scale | Equi | Equi minus Predict | Equi minus Place |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two, English | 87.8 | 93.2 | 86.6 | 88.0 | 90.0 | [−1.6, 5.3] | [−7.3, 2.0] |
| Two, Chinese | 53.0 | 55.2 | 52.8 | 52.6 | 54.8 | [−0.9, 4.1] | [−4.5, 3.3] |
| Four, English | 89.8 | 87.6 | 88.6 | 88.6 | 87.8 | [−3.6, 0.3] | [−1.7, 2.2] |
| Four, Chinese | 36.2 | 39.0 | 36.4 | 35.4 | 36.8 | [−1.7, 3.2] | [−8.0, 2.2] |
| Four, Spanish | 28.4 | 27.0 | 29.0 | 27.4 | 26.4 | [−6.9, 0.3] | [−6.9, 5.0] |
| Four, German | 29.4 | 30.0 | 28.8 | 30.6 | 28.6 | [−5.9, 3.7] | [−5.9, 1.3] |

The first five columns are the mean numbers of complete successes per training order. The final two are paired paragraph intervals in percentage points after averaging the five orders. The equidistant update stayed within the prescribed five-point tolerance against Predict on all four primary groups, but the lower bounds against Place reached −7.3 points on the earlier English prints and −8.0 on the four-mark Chinese pages. The joint tolerance test failed. Neither a benefit from specific distances nor a benefit from mean scale passed the planned comparisons. The study gives no evidence for fewer parameters at inference. Equi concerns a target geometry for this update, distinct from the reversible EquiSymbol output code.

## Resources and replay

One RTX 4090 D and one CPU core were used, one job at a time. The detector has 122,715 parameters and took 34.35 seconds including preparation. Each selector has 262,144 parameters. The frozen backbone contains 2,127,532,032 parameters. [Forming intact targets](teacher.json) from an earlier cache took 228.50 seconds including loading. [Obtaining edited observations](features.json) took 446.38 seconds for 6,944 questions. [Training](fit.json) took 3.14 and 3.79 seconds inside the shared job for Place and Predict. These small costs assume all frozen computation is available.

The [primary run](returns.json) took 277.78 seconds through 11,880 returns. The [further fits](controls.json) used [saved features](freeze.json) for [59,400 decisions](replicas.json), including repeats of the first order. An independent implementation reconstructed 71,280 grade entries and 150 paired intervals. The largest interval discrepancy was below $2\times10^{-17}$. Those decisions are correlated measurements of just 594 printed cases. All scores, including the failed comparisons, refer to the original final states.
