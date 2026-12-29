# Seeing more characters does not guarantee a better answer

The reader recovered a direction outside the original five candidates at 7,759 positions in the first collection and 9,970 in the second. Nevertheless, at the same answer locations, its ordered answer F1 fell on both collections. **Keep the previous page reading and the previous answer selector.** The training pictures teach recognition more reliably than they teach which reading belongs in an answer.

[Protocol](protocol.md) · [Implementation](../../../research/page_vision/) · [Numerical checks](preflight.json) · [Inference](write.json) · [Output verification](seal.json) · [Results](result.json) · [Independent recount](check.json)

## What each reader saw

The [original DuReader-vis camera](../document-eye/) gave an ordered set of unlabelled image crops. A second look at each crop supplied an intermediate 384-vector and a 96-dimensional optical direction. We kept a common set of twelve geometry features. The [training recording](collect.json) recovered the old first optical choice on all but 105 of 21,203,268 sites from 11,073 real screenshots. The [archive order correction](ordering.md) preceded training. We set aside the same 64 training screenshots for temperature choice. Each pass covered 19,100,002 weakly paired labels before masking, from 11,009 pictures. These labels depend on optical alignment and miss some true marks.

Each [local](local.json), [context](context.json), [prediction](predict.json) and [code](code.json) fit made 31,932 updates over six passes. Local sees one observation with its geometry. Context shares observations within 128-mark segments. Predict also predicts the clean optical direction at randomly hidden marks, a test of prediction in representation space. Code builds its class directions from the [algebraic construction](geometry.md) instead of borrowing the camera's directions. All four used the same one-eighth masking rate. None used the screen's answer mask to learn recognition.

## A local improvement and a whole-answer loss

Columns give mean first-choice and first-five agreement with the alignment, mean ordered F1 on answers, all in percent, then counts of exact answers after normalization. Each image has equal weight. The [320 screenshots](../mark-transfer/) and [384 other screenshots](../reading-neighbors/) are previously studied development panels. The rows above “Predict and move” keep the original answer addresses. Original page includes the reader's own contextual spelling. Five alternatives reorders the original shortlist. The final two rows rotate a question or a page within the collection.

Method | First 320 | Five | F1 | Exact | First 384 | Five | F1 | Exact
---|---:|---:|---:|---:|---:|---:|---:|---:
Independent marks | 81.64 | 86.40 | 54.55 | 10 | 81.89 | 86.67 | 59.21 | 11
Original page | — | — | 55.57 | 10 | — | — | 60.60 | 14
Five alternatives | 82.25 | 86.40 | 55.23 | 11 | 82.60 | 86.67 | 60.54 | 12
Local | 83.11 | 88.51 | 55.48 | 11 | 83.61 | 89.02 | 60.42 | 14
Context | 83.11 | 91.09 | 55.04 | 10 | 83.68 | 91.57 | 59.78 | 11
Predict | 83.11 | 91.29 | 54.93 | 10 | 83.70 | 91.80 | 59.84 | 13
Code | 82.96 | 87.50 | 55.22 | 10 | 83.51 | 88.06 | 60.09 | 10
Predict and move | — | — | 55.14 | 11 | — | — | 60.25 | 14
Other question | — | — | 20.07 | 1 | — | — | 20.83 | 1
Other page | — | — | 6.96 | 0 | — | — | 6.75 | 0

Against Original page, Predict helped on 43 pictures and hurt on 123 in the first collection. It helped on 59 and hurt on 146 in the second. Mean differences were −0.64 percentage points (95% paired limits −1.04 to −0.22) and −0.76 (−1.11 to −0.44). The intervals use 10,000 resamples of whole pictures, without multiplicity correction. Predict exceeded Context by −0.11 and +0.06 points, with both intervals spanning zero. Moving the answer selection improved address F1 from 48.09 to 48.31 and from 51.83 to 52.04. The corresponding changes in ordered F1 were uncertain. On the remaining 21 eligible screens, a descriptive check only, Predict read 83.79% of marks and scored 50.26 against 51.50 for the original page.

[Recounting](check.json) all 10,150 readings across 725 questions and 14 conditions reproduced every mean and interval. Eight physical return paths per page supplied 5,800 answer records. The other readings use those same marks. Every returned picture matched its source crops. No new independent human reading took place.

## Cost on one RTX 4090 D

Recording the training features took 1,506 s including setup. The four training loops took 177, 184, 191 and 189 s, respectively. Replaying all conditions took 377 s after loading. On the first collection, the camera averaged 190 ms per image, the second look 12.6 ms and Predict 2.0 ms. The sum with the original selection averaged 224 ms before archiving outputs. These component clocks do not include serving a complete application.

Code met the prespecified one-point margins for first-choice agreement and ordered F1 against Predict. It lost more than three points of five-choice coverage. It could regenerate 758,400 coordinates, but the existing system already shares those 3,033,600 bytes. The active branch in either case contains 1,326,432 coefficients (5,305,728 bytes), in addition to the base reader. There was no measured storage saving.
