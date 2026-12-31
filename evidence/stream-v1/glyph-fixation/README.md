# The same character seen through several windows

The best choice still depends on the question. On direct questions, Single retrieved **276 of 384** complete series without being told which publication to search. On requests to distinguish two characters in both directions it succeeded on only **10 of 96** sets. The new Marginal reader solved 59 of those sets but lost 33 direct answers relative to Single.

A request can ask for one character by name, mention a second character to exclude, or consist solely of the pictured mark. The answer here is the ordered series of drawings from the addressed page. The model selects the printed region and returns original ink in a reusable packet. Selecting a page and correctly explaining historical development are different tasks.

## Where the reader points

Several windows can place a pointer on the same mark. Fixed learns the previous distribution of target windows and their offsets. Marginal keeps half that loss and assigns the other half to the total density at the intended point. Each predicted location contributes a Gaussian kernel with a four-pixel standard deviation. This [mixture](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/) rewards different ways to find the same location. The [derivation](method.md) and [six Lean checks](kernel.json) separate location, probability and the effect of inspecting only a few windows.

Both readers have 283,807 trainable parameters. Each made 1,536 updates of 96 pictures over four passes through the identical 36,864 printed training questions. The comparison with [Single and Pair](../book-history/) changes the training mix too. Only Marginal versus Fixed isolates the effect of the loss. The edition check identified the [second edition and the supplement](editions.md) of Li Leyi's work, with 48 different subjects in each.

## Direct requests and changes of subject

A complete series requires the correct source page and the exact number and order of drawings, each at least half overlapping its reference by intersection over union. The combined search is primary. Given book restricts retrieval to the requested file. A reversal succeeds only if all four responses to both directions and both print variants are complete for one language. Direct requests count each response. All 960 requests were retained per new reader.

| Scope | Request | Units | Earlier | Single | Pair | Fixed | Marginal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | Direct | 384 | 237 | 276 | 246 | 248 | 243 |
| Combined | English | 192 | 161 | 161 | 161 | 161 | 161 |
| Combined | Chinese | 192 | 76 | 115 | 85 | 87 | 82 |
| Combined | Character alone | 192 | 161 | 161 | 161 | 161 | 161 |
| Combined | Both directions | 96 | 12 | 10 | 57 | 57 | 59 |
| Given book | Direct | 384 | 245 | 283 | 262 | 263 | 250 |
| Given book | English | 192 | 165 | 165 | 165 | 165 | 165 |
| Given book | Chinese | 192 | 80 | 118 | 97 | 98 | 85 |
| Given book | Character alone | 192 | 165 | 165 | 165 | 165 | 165 |
| Given book | Both directions | 96 | 12 | 10 | 59 | 61 | 62 |

With both books, changing the loss from Fixed to Marginal gained one direct answer and lost six, a change of −1.30 percentage points [−2.60, 0]. All five net losses came from questions written in Chinese. With the book supplied the loss grew to 13 answers. The result gives no support for the proposed change in training objective.

### Where the direct requests fail

The pointer column evaluates the chosen heading. Issued counts answers before testing their source. The last three columns successively require the addressed page, the complete sequence of drawings and the printed labels as well.

| Scope | Model | Requests | Pointer | Issued | Page | Complete | With labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | Earlier | 384 | 283 | 355 | 245 | 237 | 200 |
| Combined | Single | 384 | 329 | 356 | 284 | 276 | 232 |
| Combined | Pair | 384 | 294 | 361 | 255 | 246 | 208 |
| Combined | Fixed | 384 | 295 | 358 | 258 | 248 | 210 |
| Combined | Marginal | 384 | 289 | 361 | 252 | 243 | 206 |
| Given book | Earlier | 384 | 283 | 339 | 253 | 245 | 207 |
| Given book | Single | 384 | 329 | 348 | 291 | 283 | 239 |
| Given book | Pair | 384 | 294 | 343 | 271 | 262 | 223 |
| Given book | Fixed | 384 | 295 | 335 | 273 | 263 | 224 |
| Given book | Marginal | 384 | 289 | 325 | 259 | 250 | 213 |

Of the 384 direct requests Single located the character in 329. It returned the required page on 284, the full series on 276 and the correct printed labels as well on 232. A correct pointer alone is insufficient to establish that the right series was returned. The model received the books and their indexed pages. The score measures retrieval and localization of the drawings.

### Matched changes

Each draw keeps both languages and print variants together within a pair of subjects. We resampled 24 pairs per source file with replacement 10,000 times. Only the first row tests the primary hypothesis. The remaining comparisons describe costs, earlier readers and the checks required for use.

| Scope | Request | Contrast | Gains | Losses | Percentage points [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined | Direct | Fixed − Pair | 7 | 5 | 0.52 [-1.04, 2.34] |
| Combined | Direct | Fixed − Single | 7 | 35 | -7.29 [-10.94, -3.91] |
| Combined | Direct | Marginal − Fixed | 1 | 6 | -1.30 [-2.60, 0.00] |
| Combined | Direct | Marginal − Pair | 3 | 6 | -0.78 [-2.34, 0.78] |
| Combined | Direct | Marginal − Single | 4 | 37 | -8.59 [-11.98, -5.47] |
| Combined | English | Fixed − Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | English | Fixed − Single | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | English | Marginal − Fixed | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | English | Marginal − Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | English | Marginal − Single | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | Chinese | Fixed − Pair | 7 | 5 | 1.04 [-2.08, 4.69] |
| Combined | Chinese | Fixed − Single | 7 | 35 | -14.58 [-21.88, -7.81] |
| Combined | Chinese | Marginal − Fixed | 1 | 6 | -2.60 [-5.21, 0.00] |
| Combined | Chinese | Marginal − Pair | 3 | 6 | -1.56 [-4.69, 1.56] |
| Combined | Chinese | Marginal − Single | 4 | 37 | -17.19 [-23.96, -10.94] |
| Combined | Character alone | Fixed − Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | Character alone | Fixed − Single | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | Character alone | Marginal − Fixed | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | Character alone | Marginal − Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | Character alone | Marginal − Single | 0 | 0 | 0.00 [0.00, 0.00] |
| Combined | Both directions | Fixed − Pair | 4 | 4 | 0.00 [-5.23, 5.23] |
| Combined | Both directions | Fixed − Single | 47 | 0 | 48.96 [38.54, 59.38] |
| Combined | Both directions | Marginal − Fixed | 3 | 1 | 2.08 [-2.08, 6.25] |
| Combined | Both directions | Marginal − Pair | 5 | 3 | 2.08 [-3.13, 7.29] |
| Combined | Both directions | Marginal − Single | 49 | 0 | 51.04 [40.63, 61.46] |
| Given book | Direct | Fixed − Pair | 10 | 9 | 0.26 [-1.82, 2.34] |
| Given book | Direct | Fixed − Single | 9 | 29 | -5.21 [-8.59, -1.82] |
| Given book | Direct | Marginal − Fixed | 1 | 14 | -3.39 [-5.21, -1.56] |
| Given book | Direct | Marginal − Pair | 3 | 15 | -3.13 [-5.47, -1.04] |
| Given book | Direct | Marginal − Single | 4 | 37 | -8.59 [-11.98, -5.47] |
| Given book | English | Fixed − Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | English | Fixed − Single | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | English | Marginal − Fixed | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | English | Marginal − Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | English | Marginal − Single | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | Chinese | Fixed − Pair | 10 | 9 | 0.52 [-3.65, 4.69] |
| Given book | Chinese | Fixed − Single | 9 | 29 | -10.42 [-17.19, -3.65] |
| Given book | Chinese | Marginal − Fixed | 1 | 14 | -6.77 [-10.42, -3.13] |
| Given book | Chinese | Marginal − Pair | 3 | 15 | -6.25 [-10.94, -2.08] |
| Given book | Chinese | Marginal − Single | 4 | 37 | -17.19 [-23.96, -10.94] |
| Given book | Character alone | Fixed − Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | Character alone | Fixed − Single | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | Character alone | Marginal − Fixed | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | Character alone | Marginal − Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | Character alone | Marginal − Single | 0 | 0 | 0.00 [0.00, 0.00] |
| Given book | Both directions | Fixed − Pair | 4 | 2 | 2.08 [-3.13, 7.29] |
| Given book | Both directions | Fixed − Single | 51 | 0 | 53.13 [42.71, 63.54] |
| Given book | Both directions | Marginal − Fixed | 2 | 1 | 1.04 [-2.08, 4.17] |
| Given book | Both directions | Marginal − Pair | 4 | 1 | 3.13 [-1.04, 7.29] |
| Given book | Both directions | Marginal − Single | 52 | 0 | 54.17 [43.75, 64.58] |

### By source

The source of the requested drawings determines the row even when the reader searches both books.

| Scope | Source | Request | Units | Earlier | Single | Pair | Fixed | Marginal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 2nd ed. | Direct | 192 | 117 | 136 | 126 | 124 | 123 |
| Combined | Supplement | Direct | 192 | 120 | 140 | 120 | 124 | 120 |
| Combined | 2nd ed. | English | 96 | 82 | 82 | 82 | 82 | 82 |
| Combined | Supplement | English | 96 | 79 | 79 | 79 | 79 | 79 |
| Combined | 2nd ed. | Chinese | 96 | 35 | 54 | 44 | 42 | 41 |
| Combined | Supplement | Chinese | 96 | 41 | 61 | 41 | 45 | 41 |
| Combined | 2nd ed. | Character alone | 96 | 82 | 82 | 82 | 82 | 82 |
| Combined | Supplement | Character alone | 96 | 79 | 79 | 79 | 79 | 79 |
| Combined | 2nd ed. | Both directions | 48 | 7 | 6 | 30 | 29 | 29 |
| Combined | Supplement | Both directions | 48 | 5 | 4 | 27 | 28 | 30 |
| Given book | 2nd ed. | Direct | 192 | 124 | 143 | 138 | 137 | 130 |
| Given book | Supplement | Direct | 192 | 121 | 140 | 124 | 126 | 120 |
| Given book | 2nd ed. | English | 96 | 86 | 86 | 86 | 86 | 86 |
| Given book | Supplement | English | 96 | 79 | 79 | 79 | 79 | 79 |
| Given book | 2nd ed. | Chinese | 96 | 38 | 57 | 52 | 51 | 44 |
| Given book | Supplement | Chinese | 96 | 42 | 61 | 45 | 47 | 41 |
| Given book | 2nd ed. | Character alone | 96 | 86 | 86 | 86 | 86 | 86 |
| Given book | Supplement | Character alone | 96 | 79 | 79 | 79 | 79 | 79 |
| Given book | 2nd ed. | Both directions | 48 | 7 | 6 | 32 | 33 | 32 |
| Given book | Supplement | Both directions | 48 | 5 | 4 | 27 | 28 | 30 |

## Cost and checks

The training diagnostic inspects the eight most probable locations on a subset of the original lessons. Majority means strictly more than half of the pointer mass in those eight locations lay within eight pixels of the annotated point. The certificate is a sufficient condition using kernel likelihood and discarded mass. It uses a known training location and cannot certify a new answer.

| Reader | Fit seconds | Weight bytes | Training cases | Majority | Certified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 22.88 | 1153260 | 576 | 576 | 576 |
| Marginal | 20.67 | 1153260 | 576 | 576 | 576 |

The [two training records](fit.json) include energy samples. The [release](freeze.json) precedes scoring. The [independent check](verification.json) recounted 50 intervals and verified the [selection](result.json) of Single. The [protocol](protocol.md) fixes the score, trade-offs and decision. Source scans, return packets and individual questions stay private.

Neither new reader qualified under the original decision. We retain Single for ordinary direct questions. On reversal sets it gives 10/96 against Pair’s 57/96. A user who needs one particular form can submit that mark on its own. The reading is still fallible. Neither a location nor the drawing sequence establishes a translation, an etymology or the chronology of the forms.
