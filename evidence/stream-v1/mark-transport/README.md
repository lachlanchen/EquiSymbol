# Replacing phrases by drawings teaches location and leaves a gap in quotation

[Protocol](protocol.md) · [Training lines](course.json) · [Derivation and proof](support-result.md) · [Weights and sizes](release.json) · [Sealed replies](freeze.json) · [Scores and intervals](result.json)

An answer can occupy a long name in one print and one nameless sign in another. Training a reader to move the answer to its new position raised the number of correct locations from 42 to 674 across 1,024 requests. **Exact returns rose from 19 to 304.** The same adapted reader returned 220 exact images after question erasure. The page can suggest a plausible candidate even when the reader cannot tell which one was requested. Requiring both questions to be answered correctly before and after exchanging the signs gave nine successes in 256 paragraph and print combinations, all in Chinese.

## What the reader learned

We started from the four-block [Posterior reader](../evidence-geometry/). In each training pair both questions refer to the same page. Contract changes the printed units of the two answers and distractors on the second presentation. The target interval distribution sums the intact teacher’s probabilities over all answer intervals that coincide in the new stream. Predict adds loss on the transferred means of the hidden endpoint features and their cross moment. Repeat matches the presentation count on the intact streams. The [mathematical check](support-result.md) explains why directly transforming positions preserves total mass and can introduce new choices in the student’s search space. None of the adaptations adds inference parameters.

All models used the same [automatic camera and controlled substitutions](../inline-reading/). These questions had been used in previous studies. The 128 paragraphs each have two questions, two placements of the labels and two prints. The joint criterion counts a paragraph once per print only if all four replies are correct. A location can earn credit despite including white space or missing a stroke. Exact return requires the original single sign, with identical ink at the source address. Intact pages retain both questions without the swap. Counts over prints are descriptive because their text is shared.

| Reader | Located /1,024 | Exact /1,024 | Exact without question /1,024 | All four locations /256 | All four exact /256 | Intact locations /512 |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 42 | 19 | 17 | 1 | 0 | 206 |
| Repeat | 36 | 15 | 14 | 1 | 0 | 203 |
| Contract | 674 | 304 | 220 | 66 | 9 | 185 |
| Predict | 669 | 303 | 219 | 66 | 9 | 190 |

The two edited models succeeded on the same nine joint cases. Predict gained no case over Contract under the primary criterion. The [predictive learning](https://arxiv.org/abs/2301.08243) comparison here concerns the features of an answer's endpoints under a change of units. It does not cover other predictive objectives.

| Contract | Cut available /256 | Exact /256 | Erased /256 | All four cuts /64 | Four locations /64 | Four exact /64 | Joint gain over erasure, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|---:|
| English sans | 37 | 28 | 24 | 1 | 17 | 0 | 0.00 to 0.00 |
| English serif | 57 | 43 | 29 | 2 | 27 | 0 | 0.00 to 0.00 |
| Chinese sans | 200 | 125 | 89 | 30 | 12 | 5 | 1.56 to 15.63 |
| Chinese serif | 184 | 108 | 78 | 28 | 10 | 4 | 1.56 to 12.50 |

A single camera cell could isolate only 94 of 512 English requests and 384 of 512 Chinese requests. Among the 478 accessible cases, 304 answers were exact. Better placement alone cannot solve the missing cuts. The [next comparison](../visual-boundaries/protocol.md) holds the language weights fixed, learns physical boundaries and adds unrelated drawings to the test pages.

## Retaining ordinary reading

On 385 other development articles, weighting the four collections equally, Contract changed location by −3.40 points (95% paired interval −7.07 to −0.23) in sans and −1.79 (−4.52 to +0.77) in serif. The corresponding spelling changes were −2.58 (−6.11 to +0.42) and −1.25 (−3.66 to +1.10). Both edited models fell below the specified retention criterion. The two Chinese joint gains passed against erasure and both intact controls. The gains in English failed. **Neither adapted checkpoint qualified for deployment.** The earlier decision on the installed reader stands.

## Resources and provenance

Each reader has 16,970,204 entries including the 3,145,728 fixed assignments. Each training run took 6,018 steps over 45,842 pairs with two presentations per pair. [Repeat](repeat.json), [Contract](contract.json) and [Predict](predict.json) respectively took 125.93, 124.13 and 129.79 seconds on one RTX 4090 D. Their measured whole-board increments were 34.69, 34.70 and 36.13 kJ. The largest GPU allocation was 8.26 GiB. The collection also reused the initial reader’s frozen replies. The [release ledger](release.json) gives the network, optical resources and installation sizes. Original pages and outputs stay in the restricted archive.
