# What changes when the answer becomes a drawing?

[Design](protocol.md) · [Materials](panel.json) · [Training](training.md) · [Paired loss](objectives.md) · [Recorded replies](freeze.json) · [Full results](result.json) · [Independent count](continuity.json)

Suppose two different questions refer to two different parts of a paragraph. Replace one answer with an unfamiliar drawing. Exchange it with a distractor. The reader has to return the requested drawing twice and still find the other answer in words twice.

On 128 English and Chinese articles, the number of groups with all four answers correct rose from **42 to 82 out of 512**. This improvement mostly redistributes errors. Across 2,048 individual questions, Coupled gained 102 correct word answers and lost 92 correct drawing answers relative to Predict. It also failed to repeat the four-answer gain on the earlier set of 80 articles. We retained the deployed reader.

## What the model saw

The same eight-corpus training set supplied 45,842 paragraphs with two questions. Two drawings appeared in each of four versions. Either could replace an answer or sit elsewhere on the page. All three fits continued the same Predict model. Balanced gave the four placements equal weight. Mapped also trained from the original reader's probability distribution over possible answers, summing the probabilities of intervals that merged when a drawing replaced words. Coupled retained that transfer and assigned half of each question's answer loss to the worst placement. They each used 21,220,863 learned entries for reading, including the camera.

We kept the [128 articles](../visual-boundaries/) that had previously been tested with **both** answers drawn. The single-drawing layouts were new for this experiment. Each language has 64 articles, two prints and two choices of which answer to draw. Each combination contributes a group of four requests. Correct answers must locate the source region and return its exact picture or spell the expected words after whitespace removal. All question erasures scored zero complete groups. These are controlled visual substitutions in existing texts. They do not establish a reading of the ancient forms used as drawings.

| Reader | English groups /256 | Chinese groups /256 | Drawings /1,024 | Words /1,024 | Wrong question's drawing¹ | All 16 /128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 7 | 3 | 88 | 327 | 3 | 0 |
| Predict | 19 | 23 | 835 | 150 | 531 | 1 |
| Balanced | 26 | 24 | 795 | 173 | 427 | 1 |
| Mapped | 41 | 33 | 778 | 223 | 375 | 4 |
| Coupled | 45 | 37 | 743 | 252 | 316 | 5 |

¹ Times the model returned just the companion question's drawing when asked for words. The final column requires every mixed request in both typefaces to be correct.

**Transferring interval probabilities helped.** Mapped exceeded Balanced by 5.86 percentage points in English (95% interval 2.34 to 9.77) and 3.52 in Chinese (0.78 to 7.03). The incremental gain for Coupled over Mapped was 1.56 points in each language. The English interval ran from −1.17 to 4.30 points and the Chinese interval from 0.39 to 3.13. The evidence therefore supports the transfer term under this design. The benefit of emphasizing the hardest placement remains uncertain.

Coupled exceeded Predict by 10.16 points in English (5.47 to 15.23) and 5.47 in Chinese (2.34 to 9.77). Both it and Mapped also cleared the comparisons with Base and question erasure. The intervals use 10,000 paired resamples of whole articles in each language. They preserve all layouts, prints and repeated requests inside each article. No adjustment was made for reporting several comparisons.

## Can the same question follow either medium?

A separate [recount](../../../research/role_exchange/continuity.py) grouped the same returns by **question**. For each question and print, we required both placements with the answer drawn and both placements with it written. The requirement differs from the primary one, which pairs two questions about a shared layout.

| Reader | English /256 | Chinese /256 | Both drawing placements only | Both word placements only |
| --- | ---: | ---: | ---: | ---: |
| Base | 10 | 11 | 13 | 140 |
| Predict | 28 | 30 | 330 | 8 |
| Balanced | 36 | 29 | 302 | 11 |
| Mapped | 46 | 40 | 274 | 21 |
| Coupled | 52 | 44 | 244 | 24 |

For Coupled, **96 of 512** question and print combinations survived all four changes. On 244 others it got both drawing answers yet missed at least one word answer. On 24 the reverse occurred. In 148 it failed at least one placement in each medium. The recount also recovered the original primary counts from the individual grades.

## Why the reader stays unchanged

Every new fit retained ordinary reading within the specified three points per typeface. Even so, each failed all three safeguards involving drawings. For Coupled, English drawing responses fell from 402 to 344 out of 512 compared with Predict. Chinese word answers fell from 149 to 97 of 512 compared with Base. With distractor drawings alone, the Chinese spelling count fell from 66 to 55 of 256 compared with Base. When both answers were pictured, Coupled passed 85 of 256 four-answer groups against 85 for Predict.

On the earlier 80-article diagnostic panel, Coupled passed 34 of 196 English groups and 12 of 124 Chinese groups. Predict passed 40 and 10 respectively. Those groups are excluded from the main table. On the 385 ordinary articles, average spelling across the four collections was 41.84% and 40.86% for Coupled, against 42.21% and 41.38% for Base.

Capturing all five readers' intact and question-erased answers on 4,098 images took 662.6 seconds on one RTX 4090 D. The 81,960 responses include repeated questions on different layouts. Offline assessment took 107.5 seconds on one CPU. Neither time is a single-query speed measurement.
