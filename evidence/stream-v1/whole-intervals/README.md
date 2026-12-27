# A visual reader can quote the right passage more often

The interval reader returned the right original marks for both questions in both prints on **56 of 182 novel passages and 19 of 93 exam passages**. The earlier compact reader scored 36 and 9. The larger Plane writer scored 44 and 18 on the same pages. A question can ask for a person's name or for where the person went. To pass a page, one system has to answer both questions correctly in each of two different renderings.

| Reader | Novel pages /182 | Novel images /728 | Exam pages /93 | Exam images /372 |
|---|---:|---:|---:|---:|
| 8B Plane | 44 | 398 | 18 | 190 |
| Previous compact fit | 36 | 340 | 9 | 146 |
| Matched endpoints | 51 | 392 | 22 | 191 |
| Whole intervals | 56 | 403 | 19 | 185 |

The interval reader and Plane each scored 588 of 1,100 photographs. Their successes were distributed differently. To quote, the small model must deliver the source ink at its original locations with no missed or added strokes. Plane can write the accepted characters in its own hand and must stop. These are two ways to serve a request. Equality of the counts does not establish equivalent accuracy.

## How much can we attribute to the interval objective?

In the four-answer comparison the following changes are in percentage points. Intervals use 10,000 paired draws of complete passages separately in the two collections.

| Whole intervals compared with | Novels | Exams |
|---|---:|---:|
| Previous fit | +10.99 [4.40, 17.58] | +10.75 [2.15, 19.35] |
| Matched endpoints | +2.75 [−0.55, 6.59] | −3.23 [−10.75, 4.30] |
| 8B Plane | +6.59 [−0.55, 13.74] | +1.08 [−9.68, 11.83] |

Only the endpoint control shares the course and the starting point. The new objective alone has no established advantage. Relative to the previous small reader, both the prior model and the training material changed. Relative to Plane, the novel count clears the registered criterion but the examination count misses the required 24 pages and its lower bound falls below −5 points. We retain this as a research reader. Erasing the question or the passage removed all 2,200 replies per model. A visibly absent part is a different challenge from a plausible question without an answer.

## What one reading does

* The eye estimates centres from line pictures. A posterior over 7,900 shapes supplies vectors to an eleven-block contextual reader. The image path receives no source spelling or answer suggestions.
* The reader rates starting and ending positions. In 13,606 training views an accepted string occurred more than once. We sum over those occurrences when computing its probability. On 56,840 views an alternative from a different question on the same passage also contributed to the loss. At deployment a single legal interval is selected. The source crops form a glyph stream and a readable image.
* The two matched fits start from [HFL Chinese PERT](https://huggingface.co/hfl/chinese-pert-base-mrc/tree/9e190b7d0f52fa74f503eee54d1b0214c27f2d54), with earlier public-training exposure unknown. Both used 60,422 physical training views. Of 46,794 screened requests, 374 could not be printed, leaving 46,420. The [five original training splits](protocol.md) contributed 11,633 BiPaR, 9,904 CMRC 2018, 22,514 DRCD, and 1,269 and 1,100 C³ requests. The two evaluation collections have been used in earlier comparisons.
* Both runs used the same initial state, order, dropout draws and 11,331 optimizer steps. The endpoint and complete-interval loops took 547.16 and 558.18 s on a single RTX 4090 D. The full jobs took 569.02 and 569.11 s. Recorded board energy was 165.10 and 167.60 kJ including activity from other projects. Neither value isolates the process.
* The deployed size is 85,836,590 stored coefficients including the scanner and visual bank, compared with 8,767,123,696 in Plane. This **102.14-fold size ratio** concerns an extractive reader and a general language writer. It implies no particular speed ratio or chat capability.

An independent reconstruction checked all 6,600 returns, 2,200 issued samples and ten paired intervals. [Registration](protocol.md) · [Mathematical conditions](theory.md) · [Source allocation](roster.json) · [Training course](course.json) · [Endpoints](point.json) · [Intervals](whole.json) · [Image-only outputs](vision.json) · [Closure](closed.json) · [Scoring](result.json) · [Recount](recount.json) · [Local desk](../../../equisymbol/quotes)
