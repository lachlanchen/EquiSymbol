# Predicting the change over eight actions gave no clear translation gain

The writer trained to predict the next part of its visual answer, Ahead, scored 0.3064. With the same extra practice and the prediction gradient blocked at the writer, Detached scored 0.3058. Shifting the prediction targets within each reply, Displaced, gave 0.3074. Both paired intervals for the effect of aligned training include zero. We retain the earlier writer.

## What each system wrote

The 1,024 bilingual pairs gave 2,048 requests, with 512 in each column. En and Zh identify the requested language. Each system saw the source, wrote its own reply and decided when to stop. For the visual writers we kept the original pictures and actions. A fixed [interpreter](../evaluation.md) read each visual reply. Correctly ended replies received sentence chrF2. Missing, capped, invalid and control responses received zero. Each of the four groups has equal weight. Ends and exact matches count replies.

| Writer | OPUS En | OPUS Zh | FLORES En | FLORES Zh | Mean | Ends | Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Address | 0.3767 | 0.1669 | 0.3297 | 0.1098 | 0.2458 | 1,827 | 5 |
| Dense | 0.4088 | 0.2706 | 0.3545 | 0.2121 | 0.3115 | 1,916 | 14 |
| Shared | 0.4023 | 0.2646 | 0.3539 | 0.1978 | 0.3047 | 1,907 | 11 |
| Detached | 0.4033 | 0.2692 | 0.3501 | 0.2007 | 0.3058 | 1,894 | 13 |
| Displaced | 0.4081 | 0.2680 | 0.3531 | 0.2006 | 0.3074 | 1,903 | 12 |
| Ahead | 0.4108 | 0.2695 | 0.3438 | 0.2014 | 0.3064 | 1,899 | 13 |
| Text | 0.5431 | 0.2917 | 0.5210 | 0.2425 | 0.3996 | 2,039 | 24 |

All 13 exact matches by Ahead were on OPUS. Against a mismatched reference in the same group, Ahead gained 0.2612 and 0.2532 in OPUS English and Chinese, and 0.1613 and 0.1777 in FLORES English and Chinese. Each lower endpoint was positive. The replies thus carry information specific to a request. This test cannot establish whether a translation states the whole intended meaning.

## Isolating the forecast

| Difference | Estimate | 95% interval | Pair gains | Losses | Tied |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ahead − Detached | 0.0006 | [-0.0038, 0.0049] | 425 | 391 | 208 |
| Ahead − Displaced | -0.0010 | [-0.0052, 0.0031] | 439 | 416 | 169 |
| Ahead − Shared | 0.0017 | [-0.0033, 0.0068] | 538 | 458 | 28 |
| Detached − Shared | 0.0011 | [-0.0040, 0.0063] | 512 | 481 | 31 |
| Displaced − Detached | 0.0016 | [-0.0019, 0.0052] | 330 | 326 | 368 |
| Ahead − Dense | -0.0051 | [-0.0103, 0.0002] | 508 | 496 | 20 |
| Ahead − Address | 0.0606 | [0.0539, 0.0674] | 795 | 221 | 8 |
| Ahead − Text | -0.0932 | [-0.1002, -0.0863] | 188 | 829 | 7 |

The paired analysis averages both translation directions for each sentence pair, then averages over pairs. The central 95% intervals resample pairs 10,000 times within each corpus. A gain refers to a higher mean score on a pair. The earlier and later writers used these same test requests. We fixed this [comparison](protocol.md) before observing either round of replies. The estimates are conditional on a single fit per condition.

Shared supplied the initial weights to all three continuations. The gain of 0.0606 against the earlier Address writer includes both the previous change of drawing rule and further practice. To isolate learning from the forecast one must compare against Detached and Displaced. Even within these pairs, a win count can be misleading. Ahead gained on 439 pairs and lost on 416 against Displaced, but the losses cost enough to leave the mean slightly negative.

## Termination and serving cost

| Writer | OPUS En | OPUS Zh | FLORES En | FLORES Zh | Seconds | Board kJ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Detached | 447 | 511 | 434 | 502 | 69.13 | 8.51 |
| Displaced | 452 | 511 | 436 | 504 | 67.54 | 8.24 |
| Ahead | 458 | 511 | 425 | 505 | 64.61 | 8.02 |

There are 512 possible endings in each group. The minimum for the [decision](translations/result.json) is 461. Seconds cover batched generation and serialization. The whole-board meter also includes model restoration and any concurrent use of the board. The host and scoring pass are separate. All three writers use 54,683,238 learned parameters with a 908,352-parameter camera. The predictor and clean teacher incur [training costs](training.md) only.

On OPUS and FLORES, 54 and 87 of Ahead’s English replies reached the 192-decision limit. Against Shared this saved nine capped replies in one corpus and added eighteen in the other. All Chinese groups met the minimum for endings. The fixed lower limit for parity with the separately trained text model was −0.02 per group. All four lower endpoints fell below that limit. Ahead met 14 of 19 translation requirements. The separate text comparison and the other language tasks have their own criteria. Character overlap, valid termination and exact matches answer different questions. None is a bilingual judgment of meaning.

The [new output archive](translations/freeze.json) binds all three sets of replies to the [earlier release](../translations/freeze.json). The scorer rechecked every original group against its [published scores](../translations/result.json). The raw answers remain private. See [the scorer](../../../../../../research/glyph_law/future/translations.py) for the complete calculation.

[Reading, arithmetic and illustrated entry results](retention/) · [Does the prediction identify the next marks?](direction/)
