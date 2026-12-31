# When a customer review supports an answer

On 2,140 questions about rendered reviews, the adapted reader earned a balanced score of **60.73**. The original reader earned 40.26. Choosing a new confidence cutoff alone took it to 52.31. Training on reviews accounted for a further 8.42 points (95% interval 6.84 to 9.94).

[Protocol](protocol.md) · [Sources](inventory.json) · [Training](review.json) · [Test selection](sources.json) · [Joint output record](seal.json) · [Results](result.json) · [Independent recount](check.json)

## Learning when to answer

The [development comparison](../customer-questions/) found many questions for which the model quoted a review that supplied no answer. SubjQA asks about a particular experience. Does the reviewer say whether a room was quiet? Finding a comment about the room can help locate evidence, but the review might say nothing about noise.

We adapted the [bilingual window reader](../reading-windows/) on the training portion of [SubjQA](https://aclanthology.org/2020.emnlp-main.442/). We reserved whole groups of titles for threshold selection. The split excludes any review shared with calibration from optimization. Training used all supported locations of the answer. Where the annotation indicated an answer but the words could not be aligned to a legal quotation, the supervision said only that an answer existed. The procedure is in [training locations](addresses.md).

Of 7,667 publisher training examples, we reserved 1,229 by title and excluded 301 outside the layout limits. We used 2,590 with marked quotations, 88 with coarse positive labels and 3,459 negatives. Four passes gave 24,548 visits in 1,414 optimizer updates (36.61 s for the update loop on one RTX 4090 D). The reported model is the terminal state.

We compared the original decision with a recalibrated decision that uses the odds of any quotation. We evaluate the adapted reader on the same pictures using its own calibration. The cutoffs are 2.23394 and 0.942823, respectively. We chose both on pictures of the reserved training groups, with the ordinary most probable interval.

A second rule, **overlap**, selects the interval with the largest expected F1 against positions under the model's distribution over quotations. It uses the same cutoff. The [derivation and checked identities](overlap.md) concern positions in the original stream. Two occurrences of the same word can have identical text scores and disjoint locations.

## Two pictures per request

The [original test partition](https://huggingface.co/datasets/megagonlabs/subjqa/tree/60308110d69c81899c19a5297cfc943d615a11d9) supplies 2,363 questions. The primary set contains 2,140 questions from 902 title groups. Their review text was absent from training and the earlier development comparison. The last column uses 903 questions with located reference evidence.

| Selection on pictures | Positive F1 | Positive exact | Correct declines | Balanced | Usable | Location |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 34.68 | 14.70 | 45.83 | 40.26 | 96.26 | 31.92 |
| Recalibrated | 18.31 | 7.73 | 86.32 | 52.31 | 96.26 | 17.35 |
| Recalibrated, overlap | 18.81 | 7.62 | 86.23 | 52.52 | 96.17 | 17.84 |
| Adapted | 40.73 | 31.27 | 80.73 | 60.73 | 96.36 | 39.53 |
| Adapted, overlap | 40.75 | 31.16 | 80.65 | 60.70 | 96.31 | 39.52 |

All scores are on a 0–100 scale. The balanced score is the mean of word F1 on positives and correct-decline percentage on negatives. Declining every question earns 50. The primary set has 905 positives and 1,235 negatives. The pooled F1 and exact columns below give equal weight to each question. A correct decline on a negative earns full credit. No failed input earns credit.

| Policy | Overall F1 | Overall exact | False declines | False quotations | Read failures | Unidentified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 41.12 | 32.66 | 191 | 608 | 77 | 3 |
| Recalibrated | 57.56 | 53.08 | 569 | 108 | 77 | 3 |
| Recalibrated, overlap | 57.72 | 52.99 | 568 | 108 | 77 | 5 |
| Adapted | 63.81 | 59.81 | 415 | 178 | 77 | 1 |
| Adapted, overlap | 63.78 | 59.72 | 415 | 178 | 77 | 2 |

Calibration alone more than halved the number of unsupported quotations but cut positive F1 from 34.68 to 18.31. With supervised adaptation the reader recovered to 40.73. It declined 415 questions with an answer and quoted 178 times when the label said none was available. Another 77 requests failed before a usable decision. The overlap decision changed positive F1 by just 0.02 points and missed its criterion.

| Primary comparison in points | Difference or level, 95% interval |
| --- | ---: |
| Adapted minus original, balanced | 20.47 [18.36, 22.61] |
| Adapted minus recalibrated, balanced | 8.42 [6.84, 9.94] |
| Calibration alone, balanced | 12.06 [10.33, 13.76] |
| Overlap gain after adaptation, positive F1 | 0.02 [-0.37, 0.38] |
| Overlap gain before adaptation, positive F1 | 0.50 [-0.14, 1.13] |
| Adapted, balance | 60.73 [58.83, 62.61] |
| Adapted, pictures minus type, balance | 0.01 [-0.27, 0.29] |
| Adapted, intact minus displaced, positive F1 | 35.77 [32.59, 38.95] |
| Adapted, overlap, balance | 60.70 [58.78, 62.58] |
| Adapted, overlap, pictures minus type, balance | -0.12 [-0.40, 0.16] |
| Adapted, overlap, intact minus displaced, positive F1 | 35.74 [32.59, 38.89] |

For each draw we resampled normalized titles within each domain and kept the variants and questions together. The limits are ordinary percentiles of 10,000 paired draws, conditional on the fits. In the displacement condition the same question image appears with a different review image from the same domain. The comparison measures dependence on the original review. A new review may incidentally discuss the same thing.

## Scope and limitations

| Collection | Questions | Titles | Unadapted | Adapted | Selected F1 on positives | Selected declines | Selected balance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 2,363 | 916 | 40.13 | 60.50 | 40.94 | 80.06 | 60.50 |
| books | 332 | 164 | 36.89 | 55.09 | 27.06 | 83.12 | 55.09 |
| electronics | 345 | 200 | 37.22 | 60.73 | 42.63 | 78.84 | 60.73 |
| grocery | 500 | 149 | 40.46 | 61.60 | 41.35 | 81.85 | 61.60 |
| movies | 279 | 191 | 34.72 | 53.12 | 25.94 | 80.30 | 53.12 |
| primary | 2,140 | 902 | 40.26 | 60.73 | 40.73 | 80.73 | 60.73 |
| restaurants | 244 | 105 | 46.87 | 61.45 | 32.06 | 90.85 | 61.45 |
| tripadvisor | 440 | 93 | 37.86 | 60.57 | 51.75 | 69.40 | 60.57 |
| unseen question | 1,831 | 831 | 40.11 | 59.38 | 36.13 | 82.63 | 59.38 |
| unseen title | 367 | 300 | 39.67 | 61.82 | 42.28 | 81.36 | 61.82 |

The six domain rows and the unfamiliar-title and unfamiliar-question analyses use subsets of the primary rows. Reviews, titles and questions have different patterns of repetition. These counts do not establish that a quoted phrase or even a review was absent from every earlier corpus.

The lowest balance was 53.1 for movies and the highest was about 61.6 for groceries. With a previously unseen normalized title the adapted reader scored 61.8 across 367 questions. Excluding repeated questions gave 59.4 across 1,831 examples. On the full primary set the picture interface was close to the typed one. These are controlled typeset inputs. Phone cameras, colored backgrounds and poor focus could create other errors.

The adapted model with the ordinary interval decision qualifies as a separate option for review questions. It accepts a review and a question and can return a quotation with its position or decline. Check the highlighted wording. A decision about availability can be wrong, and a selected span need not answer the question completely.

The [two](joint-answers.json) [readers](review-answers.json) produced outputs before the scoring join. A [separate implementation](../../../research/review_reading/check.py) checked 35,445 question, input and policy combinations and 11 intervals. Original test questions, answers, pictures, packets and per-review records stay private.
