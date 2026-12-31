# Learning where a teacher looked

The shared reader lost accuracy when the teachers showed it where to look. On three collections given equal weight, Places lost 0.98 F1 points against Actions and 1.89 against Start. Both paired intervals exclude zero. The English conversation specialist still leads the best of these students by 20.08 points.

A teacher can make the right choice to quote the page and still select the wrong figure. [Six Lean results](kernel.json) distinguish this problem from the decision to answer. The [loss derivation](law.md) explains which location errors a teacher can pass on to a student.

## One student architecture

All three fits began with the [same English conversation model](../turn-memory/). All used the same 269,983 training questions twice, with 35,835 updates. No collection labels were supplied to the reader. It retained a physical address for every available quotation and a small bank of short replies.

* **Start** used only the original annotation losses.
* **Actions** also imitated each specialist's probability of quoting, declining or returning each individual short answer. The teacher did not reveal its predicted location.
* **Places** added the teacher's conditional cross entropy over all supported intervals, weighted by its probability of quoting.

The two specialists were frozen. Words taught conversations. Joint taught the other lessons. The student saw the same inputs as the teacher. Neither model supplied evaluation labels. Both teachers are needed only during training.

| Student | Teacher parameters in training | Training seconds | Peak allocated GiB | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Start | 0 | 1069.4 | 8.93 | 319.1 |
| Actions | 44,825,828 | 1333.8 | 9.10 | 398.9 |
| Places | 44,825,828 | 1354.4 | 9.10 | 404.9 |

The student updated 22,639,869 parameters in a reader of 32,066,037. The teacher column gives the extra network parameters loaded for supervised imitation. Energy is the change in the entire board counter over the timed training interval on one RTX 4090 D. It omits host energy. The [preflight](preflight.json) checked the loss, its derivatives and restoration. All three final fits finished the prescribed order without an intermediate selection.

## What came back?

| Collection | Questions | Groups | Specialist | Shared | Start | Actions | Places |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC | 1244 | 180 | 49.52 | 41.97 | 42.89 | 40.00 | 37.64 |
| CJRC | 1152 | 123 | 71.75 | 71.20 | 70.26 | 70.61 | 70.69 |
| CoQA | 7983 | 500 | 74.95 | 54.04 | 54.87 | 54.68 | 54.02 |
| Earlier panel | 400 | 100 | 55.73 | 53.34 | 52.53 | 52.62 | 52.16 |

Entries are F1 points on the fixed [development panels](../shared-turns/). The specialist is Joint for QuAC and CJRC and Words for the two conversation panels. Shared has the same ordinary training signal as Start and a different initialization. The earlier panel is reported separately.

| Places compared with | Start | Actions | Specialist |
| --- | ---: | ---: | ---: |
| QuAC | -5.25 [-7.02, -3.51] | -2.37 [-3.89, -0.84] | -11.88 [-13.99, -9.72] |
| CJRC | 0.44 [-0.51, 1.41] | 0.09 [-0.73, 0.89] | -1.05 [-2.74, 0.68] |
| CoQA | -0.85 [-1.48, -0.22] | -0.66 [-1.24, -0.07] | -20.93 [-22.42, -19.44] |
| Earlier panel | -0.37 [-2.15, 1.30] | -0.45 [-2.07, 1.07] | -3.57 [-6.20, -0.90] |
| Equal mean | -1.89 [-2.59, -1.19] | -0.98 [-1.60, -0.37] | — |

The primary comparison gives one third of the weight to each of the first three collections. Intervals use 10,000 paired group resamples, independent between collections. Conversation groups stay in their own domain. These comparisons reuse development sets. The intervals condition on the trained weights and do not cover variation from training again.

The largest cost came on QuAC. On the 1,064 turns after the first, showing Places the earlier question reduced F1 by 6.92 points relative to withholding it (95% interval −9.32 to −4.53). Actions lost 4.37 points (−6.69 to −2.01) and Start 0.45 (−2.43 to 1.47). The student can be sensitive to its reading history even when it quotes from the right article.

## Answering and declining

| Reader | Answerable F1 | Right declines | All declines | Decline precision | Exact | Usable | Substitute F1 | JPEG F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC · Joint | 46.49 | 119/175 | 296 | 40.20 | 34.16 | 1240 | 14.83 | 50.02 |
| QuAC · Shared | 36.78 | 129/175 | 399 | 32.33 | 29.50 | 1241 | 14.11 | 42.23 |
| QuAC · Start | 37.00 | 138/175 | 421 | 32.78 | 31.03 | 1242 | 14.16 | 43.46 |
| QuAC · Actions | 35.14 | 122/175 | 406 | 30.05 | 29.02 | 1242 | 13.83 | 40.88 |
| QuAC · Places | 31.92 | 127/175 | 439 | 28.93 | 26.69 | 1241 | 13.83 | 38.05 |
| CJRC · Joint | 70.46 | 217/287 | 407 | 53.32 | 64.32 | 1149 | 25.48 | 71.85 |
| CJRC · Shared | 75.40 | 168/287 | 277 | 60.65 | 61.89 | 1149 | 24.38 | 71.28 |
| CJRC · Start | 75.88 | 153/287 | 264 | 57.95 | 61.72 | 1149 | 23.58 | 70.42 |
| CJRC · Actions | 75.88 | 157/287 | 267 | 58.80 | 61.98 | 1149 | 24.32 | 70.69 |
| CJRC · Places | 76.34 | 154/287 | 264 | 58.33 | 61.98 | 1149 | 24.08 | 70.84 |

On questions without an answer, a correct decline earns full credit. The substitute and JPEG columns use all questions. Substitution exchanges the picture. The [protocol](protocol.md) also tests the effect of removing the previous question on later English turns.

| Student vs specialist | QuAC | CJRC | CoQA | History passes |
| --- | ---: | ---: | ---: | ---: |
| Start | -6.63 [-8.73, -4.43] | -1.49 [-2.99, 0.02] | -20.08 [-21.48, -18.65] | No |
| Actions | -9.51 [-11.75, -7.24] | -1.14 [-2.75, 0.48] | -20.27 [-21.68, -18.82] | No |
| Places | -11.88 [-13.99, -9.72] | -1.05 [-2.74, 0.68] | -20.93 [-22.42, -19.44] | No |

The new readers declined too often on QuAC. On CJRC, Places raised answerable F1 from 70.46 to 76.34, but recovered only 154 correct declines against Joint’s 217. All students missed the retention requirements on QuAC and CoQA. Keep the specialists available separately. This result rules out a gain from these location targets at the tested weight. It leaves open how a reader should resolve conflicting instructions on the same picture.

The [independent check](check.json) covers 100,046 scored records and 104 intervals. The [weights and inputs](seal.json), [aggregate results](result.json) and [training and scoring code](../../../research/reading_together/) preserve separate answer, spelling and placement checks. Original pages, marks and conversations remain private.
