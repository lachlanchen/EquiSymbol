# Can extra coordinates improve answers from Chinese writing?

[Comparison](result.json) · [Independent score check](check.json) · [Design](protocol.md) · [Mathematics](calculation.md) · [Lean](../../../research/formal/ThirdCoordinate.lean)

An extra coordinate reduced transcription errors relative to both matched controls. It did not earn more exact answers than the control with the same number of weights. On 71 new passages Cross gave 30 exact answers in 284 trials, Row 33 and the previous camera 32. No candidate met the rule for application testing.

## What changed inside the camera

An extension character has one of 128 row addresses and one of 64 column addresses. If the reader predicts them independently, an extra layer before that choice still leaves an exact constraint. Pick any two rows and columns at one frame. The products down the two diagonals are equal. Raising the probability of both diagonal signs therefore forces probability onto the two unwanted combinations.

Cross multiplies each address probability by a third score shared with 63 others, indexed by the bitwise exclusive OR of its row and column. An exact normalizer uses a Walsh transform. The [formal argument](calculation.md) proves when this change can distinguish the diagonals. Row adds the same number of weights but its extra score depends only on the row. It preserves the equality. Neither intervention changes how the model writes a reply.

The first two continuations kept all 2,019,774 camera parameters. Row and Cross added 24,511 parameters apiece. The starting camera is Hands. Repeat continues its course. Cover, Row and Cross replace part of each training pass with examples that together use all 247,099 variant drawings. Repeat sees the original mixture. Each comparison starts with the same earlier weights.

## Two questions per picture

The new panel has 71 distinct Chinese creative writing passages from [M2QA](https://arxiv.org/abs/2407.01091). Each appears in UKai and Long Cang. The system sees a rendered passage and receives two typed questions separately. A second pass keeps the questions and shifts the pictures to the next passage. The controls use earlier English and Chinese panels with two standard fonts and a further pair of Chinese fonts on the older pages. The same renderers were available in development. These tests concern printed fonts that imitate handwriting. No claim is made for personal handwriting or complete exclusion from pretraining.

| Camera | Exact / 284 | Both / 142 | Shifted exact | F1 (%) | Page edits per 100 signs | Delivered |
|---|---:|---:|---:|---:|---:|---:|
| Hands | 32 | 3 | 3 | 21.04 | 25.47 | 284 |
| Repeat | 31 | 2 | 3 | 22.23 | 23.29 | 284 |
| Cover | 26 | 2 | 4 | 20.41 | 27.44 | 284 |
| Row | 33 | 2 | 3 | 21.07 | 27.01 | 284 |
| Cross | 30 | 3 | 3 | 21.93 | 23.41 | 284 |

Page errors average the edit fraction within a view. Both counts complete two-question successes on a single picture. An undelivered reply earns zero. The following differences use 10,000 paired resamples of complete passages, keeping fonts and questions together. Intervals are unadjusted 95% percentiles at the fitted weights. Positive values favour the first method in each column.

| First versus second | Exact gain (points) | Fewer edits per 100 signs |
|---|---:|---:|
| Repeat versus Hands | -0.35 [-3.17, 2.46] | 2.18 [1.65, 2.71] |
| Cover versus Hands | -2.11 [-5.28, 0.70] | -1.96 [-2.50, -1.45] |
| Cross versus Hands | -0.70 [-3.17, 1.76] | 2.06 [1.54, 2.58] |
| Cover versus Repeat | -1.76 [-3.87, 0.35] | -4.14 [-4.70, -3.59] |
| Cross versus Cover | 1.41 [-1.06, 3.87] | 4.03 [3.52, 4.53] |
| Cross versus Row | -1.06 [-3.87, 1.41] | 3.60 [3.01, 4.21] |

Cross reduced mean transcription error by 3.60 points against Row and 4.03 against Cover. The differences in exact answers went in opposite directions, and both intervals include zero. Cross answered both questions on only three of the 142 pictures. Cover had a higher transcription error than Repeat. More complete practice also changed which signs appeared together.

## Earlier passages

| Camera | English | Chinese | Chinese in UKai and Long Cang |
|---|---:|---:|---:|
| Hands | 327/512 | 175/512 | 73/512 |
| Repeat | 326/512 | 175/512 | 81/512 |
| Cover | 328/512 | 176/512 | 74/512 |
| Row | 329/512 | 174/512 | 65/512 |
| Cross | 324/512 | 176/512 | 74/512 |

Keep the existing reader. On the earlier UKai and Long Cang pages, Repeat added eight exact answers against Hands. It lost one on the new passages. These are correlated measurements with one training seed. In a subsequent source-only count, 227 of the 229 passages the printer rejected failed only on whitespace, principally line breaks. Two had other unsupported marks. This limits the population here. Testing the omitted pages requires a separate layout rule.

## Equipment and reproducibility

Each continuation started from Hands with a fresh optimizer and used 32,768 updates of 96 examples. All ran serially. The four training intervals were [Repeat](repeat.json) 522.6 s, [Cover](cover.json) 524.7 s, [Row](row.json) 546.0 s, [Cross](cross.json) 551.6 s. The [release](restore.json), [measurements](read.json) and [source roster](source.json) distinguish fitting, restoration and actual inference. The check covers 10,520 replies. Trial-level and summary counts refer to the same receipts.

[The follow-up](../story-layout/) treats whitespace as layout. On 226 additional stories Cross reduced transcription errors relative to Row by 3.58 per 100 signs. It gave 167 exact replies and Row gave 168, from the same 904 questions.
