# Does a second drawing change the missing word?

[Design](protocol.md) · [Derivation](theory.md) · [16 Lean results](proof.json) · [Earlier reader](../writing-phrases/) · [Recount](recount.json)

On the same Chinese passages, the new image head wrote **402 more exact expressions on Development sans and 245 more on Out sans**. In serif it lost 70 and 26. It stayed within the planned two percentage points of both word classifiers despite using 255,296 head parameters against 1,481,095. The classifiers still wrote more correct words on all four comparisons.

**Most of the gain was available without training again.** Applying the same averaging rule to the old weights recovered 357 and 246 additional expressions in sans. Using the old serif bank alone for sans passages did even better. The new fit passed the primary and parameter criteria, but its advantage over pooling at test time remains unresolved. Its final mixture also missed the retention rule. The [prior writer](../../../models/glyph-stream/writing-phrases/) remains the released model.

## The word and its typeface

One reader sees only the visible context, up to 30 marks on each side of a four-character gap. It must write four glyphs in that typeface. A learned encoder has a sans and a serif drawing for each of 3,847 candidate expressions. The [previous fit](../writing-phrases/fit.json) used just the matching set of targets in each update. This time the image head learns one key by averaging **unit vectors for the two complete drawings**. We keep the average at its actual length. Increasing disagreement between two prints then reduces the length of the key. At inference, the writer scores one bank of vectors, selects a word and returns its four marks in the observed typeface.

We held the 553,696 ChID training gaps, visible type, initial state, example order, update schedule and losses fixed. The previous and new fits each include a conventional word classifier, four marginal character predictions and a mixture that can produce strings outside the bank. [ChID](https://aclanthology.org/P19-1075/) supplies ten options per group. We separated two questions.

* **Write the word.** Score complete output drawings on all 23,011 Development and 27,704 Out gaps in each typeface. A single wrong mark loses credit. Each of the four positions matters.
* **Pick from ten.** Once the writing is frozen, present the ten options and choose independently at each gap. The image head scores only words from its bank. The mixture can also score options through its character law.

Both collections had been measured before this design. Results are paired diagnostics on one training order. The official Test set was left out.

## Writing without a list

| Correct words | Dev sans | Dev serif | Out sans | Out serif |
|---|---:|---:|---:|---:|
| Four marginals | 1,047 | 1,093 | 463 | 470 |
| Previous image head | 3,058 | 3,608 | 1,773 | 2,106 |
| Previous fit, opposite type | 3,484 | 3,133 | 2,059 | 1,825 |
| Previous fit, both keys | 3,415 | 3,484 | 2,019 | 2,081 |
| New fit, opposite type | 3,168 | 3,293 | 1,858 | 1,918 |
| New fit, matching type | 3,227 | 3,273 | 1,850 | 1,902 |
| New fit, both keys | 3,460 | 3,538 | 2,018 | 2,080 |
| Previous mixture | 3,059 | 3,608 | 1,773 | 2,106 |
| New mixture | 3,459 | 3,538 | 2,018 | 2,080 |
| Previous word table | 3,770 | 3,830 | 2,308 | 2,358 |
| New word table | 3,703 | 3,773 | 2,225 | 2,308 |

Previous and new denote different sets of learned weights. Opposite type changes only the bank used in scoring. The experiment with both drawings on the previous weights pools the two sets of scores at prediction time alone. The concurrent table is trained alongside the drawing head on the same state. Each gap has the same text across the two prints. An optical reading can change, and the glyph vectors can differ even when it stays fixed.

On Development sans the 402 extra successes came from 1,247 gains and 845 losses. Switching to the old serif bank on that same sans input gave 3,484 exact replies, 24 more than the newly fitted pool. The earlier fit ended in serif. This comparison cannot establish whether the order of training caused that difference.

The new mixture changed exact recovery on Development sans from 13.29% to 15.03% and on Out sans from 6.40% to 7.28%. It still missed every free answer outside the bank. It gained 1,587 and 954 individual glyphs in sans but lost 254 and 169 in serif. The [rule for deployment](protocol.md) allowed no point loss in any of these four position scores. Both serif intervals include zero.

## Choosing from a list

| Correct choices | Dev sans | Dev serif | Out sans | Out serif |
|---|---:|---:|---:|---:|
| Previous image head | 12,802 | 13,590 | 12,404 | 13,215 |
| New fit, both keys | 13,561 | 13,664 | 13,087 | 13,334 |
| Previous mixture | 12,802 | 13,590 | 12,404 | 13,215 |
| New mixture | 13,561 | 13,663 | 13,087 | 13,335 |
| Previous word table | 13,359 | 13,566 | 12,775 | 12,830 |
| New word table | 13,486 | 13,594 | 12,762 | 12,812 |

## Paired differences in percentage points

The first five rows compare the newly trained pooled image head with each named control. The last three compare mixtures before and after the change, with positive values favouring the new fit. Intervals give the 2.5th and 97.5th percentiles of 10,000 paired resamples of complete competition groups, weighting each gap equally. These intervals omit training variability and the effect of choosing a hypothesis after the earlier experiment.

| Comparison | Dev sans | Dev serif | Out sans | Out serif |
|---|---:|---:|---:|---:|
| Previous head | +1.75 [+1.35, +2.14] | −0.30 [−0.69, +0.06] | +0.88 [+0.60, +1.15] | −0.09 [−0.38, +0.18] |
| Previous fit, both keys | +0.20 [−0.20, +0.58] | +0.23 [−0.14, +0.60] | −0.004 [−0.28, +0.26] | −0.004 [−0.28, +0.27] |
| New fit, matching type | +1.01 [+0.75, +1.27] | +1.15 [+0.88, +1.41] | +0.61 [+0.42, +0.78] | +0.64 [+0.47, +0.82] |
| New word table | −1.06 [−1.38, −0.72] | −1.02 [−1.36, −0.69] | −0.75 [−0.98, −0.51] | −0.82 [−1.07, −0.58] |
| Previous word table | −1.35 [−1.75, −0.94] | −1.27 [−1.67, −0.86] | −1.05 [−1.34, −0.76] | −1.00 [−1.29, −0.71] |
| Mixtures, free | +1.74 [+1.35, +2.13] | −0.30 [−0.69, +0.06] | +0.88 [+0.60, +1.15] | −0.09 [−0.38, +0.18] |
| Mixtures, glyphs | +1.72 [+1.33, +2.11] | −0.28 [−0.65, +0.09] | +0.86 [+0.58, +1.14] | −0.15 [−0.44, +0.12] |
| Mixtures, choices | +3.30 [+2.70, +3.90] | +0.32 [−0.26, +0.88] | +2.47 [+1.90, +3.04] | +0.43 [−0.10, +0.98] |

## What did the geometry guarantee?

For a fixed context and weights, scoring the mean key gives the normalised geometric mean of the two distributions. The reduction from **average single-print log loss** to that of the pool is the negative logarithm of their Bhattacharyya coefficient. It holds for every word in the bank. It is also the largest possible worst-word reduction against that average. The [Lean proof](../../../research/formal/PairedLetters.lean) treats the unrounded computation. It does not bound top-one accuracy or guarantee a gain against a separately fitted classifier.

Each entry gives nats per supported target in matching type, opposite type and pooled form, followed by the saving relative to their mean single-type loss. We exclude seven gaps whose terms were outside the bank across the two collections here only. Their misses stay in the free scores.

| Loss and reduction | Dev sans | Dev serif | Out sans | Out serif |
|---|---:|---:|---:|---:|
| Previous fit | 6.103 / 5.827 / 5.823 / 0.142 | 5.769 / 6.051 / 5.768 / 0.142 | 7.325 / 7.119 / 7.070 / 0.152 | 7.057 / 7.271 / 7.012 / 0.152 |
| New fit | 6.034 / 6.040 / 5.795 / 0.242 | 5.989 / 5.983 / 5.745 / 0.241 | 7.359 / 7.362 / 7.098 / 0.262 | 7.323 / 7.316 / 7.058 / 0.262 |

Although pooling helped more relative to the two prints in the new fit, comparing pooled losses *between* fits favoured the new one only on Development. On Out the loss rose by 0.029 nats in sans and 0.045 in serif. The loss of the two separate views can itself rise when learning only constrains their mean.

The maximum discrepancy between the predicted and measured saving for a supported target in the new fit was below 0.000008 nats. The margin certificate covered 101,429 of 101,430 compiled decisions on that fit and all 101,430 on the previous fit. The one unresolved numerical comparison also matched directly. All compiled winners equalled those of the explicit two-score calculation.

## Stability across inputs

These counts ask whether both inputs gave the same *spelling*, even when wrong. The second and third populations within each split partition the first according to whether the two optical windows have identical indices. “Pool at test” uses previous weights. “Same” uses the new weights with only the matching bank.

| Population | Gaps | Previous | Pool at test | Same | Pool at fit | Old table | Table |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev, all gaps | 23,011 | 8,522 | 12,934 | 7,113 | 13,107 | 13,152 | 13,207 |
| Dev, same indices | 23,004 | 8,521 | 12,931 | 7,111 | 13,104 | 13,149 | 13,205 |
| Dev, different indices | 7 | 1 | 3 | 2 | 3 | 3 | 2 |
| Out, all gaps | 27,704 | 8,408 | 13,885 | 6,698 | 14,390 | 14,101 | 14,433 |
| Out, same indices | 27,701 | 8,408 | 13,885 | 6,698 | 14,390 | 14,101 | 14,433 |
| Out, different indices | 3 | 0 | 0 | 0 | 0 | 0 | 0 |

Excluding every competition group with a detected earlier pretraining match gives the following exact counts. These screens cannot exclude an earlier occurrence of the same idiom or story in different words.

| No earlier exact match | Dev sans | Dev serif | Out sans | Out serif |
|---|---:|---:|---:|---:|
| Included | 22,959 | 22,959 | 27,440 | 27,440 |
| Previous image head | 3,050 | 3,599 | 1,751 | 2,080 |
| New fit, both keys | 3,451 | 3,531 | 1,997 | 2,057 |
| Previous word table | 3,761 | 3,818 | 2,278 | 2,333 |
| New word table | 3,691 | 3,761 | 2,194 | 2,281 |

## Cost and decision

One RTX 4090 D used mixed bfloat16 training for 17,304 steps. The [trial](trial.json) was discarded before [training](fit.json). The new and previous loops took 1,567.65 and 1,555.12 seconds, with whole-board increments of 468.68 and 465.05 kJ. Peak allocated memory on the new fit was 8,269,124,608 bytes. These are single runs, including all auxiliary losses. The two heads share a reader with 17,914,496 parameters. The factor of 5.80 applies to their 255,296 and 1,481,095 parameters alone. The full fit used 19,651,272. Removing the auxiliary word table leaves 18,170,177 parameters and still requires the drawing bank.

[Free inference](free.json) emitted 912,870 four-cell strips under nine conditions. The [pixel check](frozen.json) verified 97,500 distinct bitmaps and recovered all 101,430 earlier matching-head responses. The [choices](choices.json) reproduced these free decisions across all nine conditions. We checked all [ten-way scores](seal.json) before joining the original [targets and results](result.json). With the three archived controls included, a [second calculation](recount.json) checked 1,217,160 responses, 12,171,600 scores and 156 intervals. Every interval agreed.

These findings favour keeping print and choice separate in the implementation. A single bank can serve more than one hand. Learning it again did not establish a further free-writing gain here.

## The same questions at the desk

On [ten earlier demonstration requests](service.json), the first free gain was the only one. A problem had already been discovered. The earlier answer called for prevention. The next called for repair.

| Case | Original output |
|---|---|
| Earlier, example 8 | [![Earlier writer, 未雨绸缪](../writing-phrases/examples/08/text/free/answer.png)](../writing-phrases/examples/08/text/free/answer.eqg) |
| New, example 8 | [![New writer, 亡羊补牢](examples/08/text/free/answer.png)](examples/08/text/free/answer.eqg) |
| New, example 1, sans | [![New writer, 防不胜防](examples/01/text/free/answer.png)](examples/01/text/free/answer.eqg) |
| New, example 1, serif | [![New writer, 得不偿失](examples/01/serif/free/answer.png)](examples/01/serif/free/answer.eqg) |

In example 1, the loan arrives just when the factory needs it. Neither new free reply conveys that help. The two prints still produced different phrases. Free successes went from two to three across ten demonstrations, with six choices correct for both fits. All five input routes for the new model had these same totals. These sentences illustrate operation and were known during development. See [all 1,198 outputs and records](examples/), including two additional interface checks.

On a single CPU core, five warm passes through the ten typed items took a median 461 ms per pass with the classifier removed. The bank of 3,847 shared phrase keys takes 3,939,328 bytes. The drawing and key caches together take 54,449,152 bytes across the two types, in addition to 72,680,708 bytes of tensors. These timings exclude restoration. The [test code](../../../research/paired_letters/service.py) also includes a same-answer control retaining all weights. The experimental weights stay local under the original release criterion.
