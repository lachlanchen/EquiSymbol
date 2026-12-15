# Can a question put two pictures in the right order?

**An auxiliary visual prediction picked up useful information and still made the reader worse.** On 315 encyclopedia subjects, the [previous reader](../../ilm/book/biography/pairs/) answered both questions of 47.33% of the new pairs correctly. Orienting the same two strips by a predicted visual contrast gave 39.98%. Moving the auxiliary answers among questions before training gave 36.38%. We keep the original ordering.

## An answer direction in place of an answer vocabulary

The experiment borrows the idea of predicting representations from [I-JEPA](https://arxiv.org/abs/2301.08243) and [VL-JEPA](https://arxiv.org/abs/2512.10942). Unlike image masking in I-JEPA, training here uses known answer positions. Each glyph is contrast-normalized and read by the frozen 64-dimensional optical encoder. We average the nonblank vectors over an answer. On a book question we subtract the companion average. On a one-answer reading task we subtract the average of the whole passage.

Let the row vector of differences be $d$. The target is the unit vector in the direction of $d(C + 0.01 I \\operatorname{tr}(C)/64)^{-1/2}$, where $C$ is the training second moment. Zero maps to zero. A small network of ordered filters predicts this direction from the question alone. At test time we measure the contrast of the two actual responses. A negative inner product reverses the responses. A tie retains them. If either response is missing we keep both unchanged.

Negating $d$ negates its direction. In particular, reversing the input candidates leads to the same output order whenever the score is nonzero. The operation preserves the unordered pair by construction and cannot repair a missed strip. Nor can it protect a correct ordering from a bad prediction. The score is a signed agreement, not a probability.

## What counts as success

Each subject gets a year-first and a heading-first question for each of [12 new pairs](questions.json). A success requires both fields in order in both replies under the same geometric test. Results average three separate seeds. The test pages and subjects were used in earlier experiments. The wording was set by the investigators. All other original requests, refusals and erasures remain in the [evaluation](result.json).

| Question pairs | Development unchanged | Matched | Moved | Test unchanged | Matched | Moved |
|---|---:|---:|---:|---:|---:|---:|
| All new pairs | 45.32% | 37.38% | 34.23% | 47.33% | 39.98% | 36.38% |
| English | 41.21% | 39.00% | 33.66% | 43.17% | 42.24% | 36.67% |
| Chinese | 49.43% | 35.75% | 34.80% | 51.48% | 37.72% | 36.08% |
| Same characters in different order | 0 | 6.51% | 9.19% | 0 | 5.29% | 9.63% |
| Two familiar pairs | 83.22% | 78.82% | 77.51% | 86.67% | 83.02% | 80.42% |
| Two earlier rephrasings | 41.44% | 48.52% | 28.82% | 43.33% | 51.80% | 31.96% |

There are 3,504 development and 3,780 test pairs in the main comparison. In test, the first fixed matched seed recovered 288 missed pairs and lost 571 successes. The earlier pair that asks “When was X born?” rose from zero to 165/315. Conversely, the familiar pair total fell from 546/630 to 519/630. The old difficulty alone gives a misleading picture of the gain.

The difference from unchanged was −7.94 percentage points [−9.16, −6.73] in development and −7.35 [−8.59, −6.12] in test. Compared to the moved control the differences were +3.15 [1.93, 4.41] and +3.61 [2.44, 4.79]. These 95% intervals resample connected page groups. Resampling six formulations per language instead gave [−19.25, +3.12] and [−19.06, +4.26] for matched minus unchanged. The size and even direction of the effect depend on the questions. Neither [decision criterion](protocol.md) passed.

## Reproduction

The [course](training.json) contained 57,820 SQuAD, 9,608 CMRC and 20,538 DRCD training prompts and 19,376 observed book prompts. Moved training deranges the auxiliary directions within each corpus and leaves the book pairs, questions and batches intact. The rule permutes row identities. Identical targets can still coincide. The [six fits](fit.json) took 147.07 s on one RTX 4090 D with 404 MB peak allocated, across 30,240 updates. Each predictor adds 67,009 learned parameters, a fixed transform and 303,076 serialized bytes. The camera and paired encoder remain required. The matched predictors used about 22–23 effective dimensions on training book questions versus 35.73 in their targets, measured by the exponential entropy of centered singular values. The first training preparation exposed a mixed-length batch bug before any update. After correcting its mask, the reconstructed data archive matched byte for byte.

The [emissions](freeze.json) bind 14,568 new questions and the 19,424 earlier logical questions. The [replay](verified.json) verified 6,891,489,744 new logits, 188,268 decisions on unique page–question–model combinations and 1,038 page-specific address strips. Of these decisions, 89,106 involved a refusal. No candidate set changed. The first replay stopped during JSON encoding of a counter. We converted counts to portable integers and repeated the full verification. Private ledgers retain the page images, strips, per-case scores, training tensors and first gains and losses.

Use the [registered schedules](jobs.json) and the `research` modules `prepare_ilm_role`, `train_ilm_role`, `emit_ilm_role`, `replay_ilm_role` and `score_ilm_role`. The training source archive and the encyclopedia are required to reproduce the protected comparisons. [The camera crossover](spacing/) separates orientation from improvements in the original segmentation.
