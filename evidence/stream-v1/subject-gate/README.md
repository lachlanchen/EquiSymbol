# Which character did the question ask about?

On the 48 new openings, a learned choice between two visual pointers recovered complete series of drawings for 148 of 192 questions that named both a target and a distractor. The original single-subject reader recovered 78. Always using the paired pointer also recovered 148. The learned choice did not meet the criteria for switching the application.

[Protocol](protocol.md) · [Correction to training size before fitting](course.md) · [Derivation](calculation.md) · [Lean checks](kernel.json) · [New pages](openings.json) · [Inspection](panel.json) · [Weights](fit.json) · [Predictions](emit.json) · [Pixel verification](freeze.json) · [Scores](result.json) · [Recount](verification.json)

The [previous reader](../glyph-fixation/) lost direct questions when trained to distinguish two characters in a request. We kept both pointers fixed. An additional head receives the image features of the first pointer and chooses which one supplies a location. Its two-location score sums ordered products of positive responses separated by at least three time steps. Each of 16 relations needs only a running subtotal of earlier positions. The control makes the same choice using the number of occupied windows in the image, with a separate bin per eight windows.

## Find the original drawings

We selected 24 fresh openings per volume of Li Leyi’s character histories and inspected 332 drawings in reading order. We corrected the proposed cuts on two openings before training. The annotated catalogue already contains these pages. The earlier pointing lessons included 33 of the 48 headings and isolated queries had included 3. The new questions use fixed Chinese and English constructions. In the reversal test the instruction changes which character is requested while the named characters retain the same order.

A correct result locates the page, returns the right number of drawings and matches every box in sequence at an intersection over union of at least one half. Each abstention is a miss. The final column counts the requests assigned to the second pointer.

| Openings | Pointer | Direct | Reversal | One mark | Sent to Pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| New | Single | 121/192 | 78/192 | 82/96 | 0 |
| New | Pair | 132/192 | 148/192 | 82/96 | 480 |
| New | Occupied windows | 126/192 | 140/192 | 82/96 | 239 |
| New | Visual gate | 132/192 | 148/192 | 82/96 | 278 |
| Earlier | Single | 276/384 | 144/384 | 161/192 | 0 |
| Earlier | Pair | 246/384 | 300/384 | 161/192 | 960 |
| Earlier | Occupied windows | 269/384 | 239/384 | 161/192 | 374 |
| Earlier | Visual gate | 257/384 | 290/384 | 161/192 | 452 |

| New direct questions | Requests | Single | Pair | Occupied windows | Visual gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 96 | 82 | 81 | 82 | 81 |
| Chinese | 96 | 39 | 51 | 44 | 51 |
| Heading in earlier lessons | 132 | 80 | 87 | 84 | 87 |
| Heading outside those lessons | 60 | 41 | 45 | 42 | 45 |

The change is concentrated in questions in Chinese. On the new direct questions the gate sent 89 of 96 Chinese inputs to Pair and 4 of 96 English inputs. It recovered twelve more complete Chinese series than Single and lost one in English. On the earlier direct questions all 19 net losses occurred in Chinese. All four policies recovered the same number on single-mark inputs.

## Keep both readings right

For each pair of openings we tested four combinations of language and question type. Each combination requires all four answers, two targets in two print conditions, including a change in type and simulated camera distortion. The primary score is the fraction of these combinations answered completely. All four requires 16 correct answers for a pair.

| Openings | Pointer | Direct groups | Reversal groups | Total groups | All four |
| --- | ---: | ---: | ---: | ---: | ---: |
| New | Single | 23/48 | 3/48 | 26/96 | 0/24 |
| New | Pair | 23/48 | 28/48 | 51/96 | 6/24 |
| New | Occupied windows | 23/48 | 24/48 | 47/96 | 4/24 |
| New | Visual gate | 23/48 | 28/48 | 51/96 | 6/24 |
| Earlier | Single | 52/96 | 10/96 | 62/192 | 0/48 |
| Earlier | Pair | 39/96 | 57/96 | 96/192 | 2/48 |
| Earlier | Occupied windows | 49/96 | 23/96 | 72/192 | 5/48 |
| Earlier | Visual gate | 40/96 | 53/96 | 93/192 | 1/48 |

| Openings | Gate compared with | Group gains | Group losses | Difference in pp [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| New | Single | 28 | 3 | 26.04 [17.71, 35.42] |
| New | Pair | 0 | 0 | 0.00 [0.00, 0.00] |
| New | Occupied windows | 7 | 3 | 4.17 [-1.04, 10.42] |
| Earlier | Single | 43 | 12 | 16.15 [10.42, 21.88] |
| Earlier | Pair | 1 | 4 | -1.56 [-3.65, 0.52] |
| Earlier | Occupied windows | 33 | 12 | 10.94 [4.69, 17.19] |

The intervals use 10,000 paired resamples of opening pairs within volume. They measure variation across openings for these fixed questions and weights. Some forms of a question are shared across openings.

The gate gained 28 complete groups over Single on the new openings and lost three. At group level it agreed with Pair on every success and failure. Relative to the occupied-width control it gained seven and lost three. The interval includes zero. On the earlier pages the gate recovered 53 of 96 reversal groups against 57 for Pair. The training labels distinguish question collections. These results leave open how much of the choice uses the shape of a familiar construction.

## Cost and choice

The gate has 8,546 fitted parameters in 34,696 bytes. Six passes through 36,864 printed questions took 2,304 updates and 8.19 seconds inside the training loop. The two frozen pointers together have 567,614 parameters in 2,306,520 bytes. These counts exclude the downstream camera and the book catalogue. Evaluation of all four policies shared the same two pointer calls per request. Its 452.5 seconds on one CPU core include image restoration and output recording, so they cannot be used as a latency estimate for one policy. We checked 158 distinct returned pages against the original scans and reproduced the earlier pointer decisions.

The ordinary reader retains Single. The fixed release criteria required a positive lower limit over Pair on new groups and at most a three-point loss on earlier direct requests. The lower limit was zero and the loss was 4.95 points. The [learned weights](../../../models/glyph-stream/subject-gate/) are available for study. The task recovers drawings in an existing catalogue. Their captions and the historical interpretation of each change were outside the score.

**Scoring correction.** The first scoring process stopped on an absent caption field after the [output record](freeze.json) had closed. We retained its log (SHA-256 b0fc79663bb0e1355f897d0e2bcb9e83e83494221ea62c825ef412d6d0da7a4b, 2.20 CPU seconds) and used only the original box count, order and overlap comparison in the scoring helper. A second implementation recounted every grade. Neither training nor image generation was repeated.
