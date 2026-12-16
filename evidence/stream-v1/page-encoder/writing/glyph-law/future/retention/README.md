# Predicting later marks did not preserve reading and arithmetic

**English reading and Chinese arithmetic fell below the required level.** On the 512 English MLQA questions Ahead produced 294 exact answers against 311 with Shared, with seven gains and 24 losses. The difference was −3.32 percentage points (paired 95% interval −5.47 to −1.17). On 640 Chinese arithmetic items it gained one and lost 20, a difference of −2.97 points (−4.38 to −1.72). Detached and Displaced also lost English reading answers. Extra practice alone can thus change the balance between these tasks.

The same visual writer trained on all tasks and generated every answer without the forecast head. We [fixed the comparisons](../protocol.md) before looking at the answers. Each row counts successes. The last column shows a difference in percentage points. Several rows refer to the same requests with a different picture or order.

| Test | n | Address | Shared | Detached | Displaced | Ahead | Ahead − Shared (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic EN | 640 | 283 | 251 | 246 | 277 | 249 | -0.31 |
| Arithmetic ZH | 640 | 61 | 45 | 34 | 36 | 26 | -2.97 |
| MGSM EN | 250 | 6 | 8 | 6 | 6 | 8 | 0.00 |
| MGSM ZH | 250 | 1 | 1 | 4 | 2 | 3 | 0.80 |
| XQuAD EN | 1190 | 744 | 756 | 749 | 759 | 753 | -0.25 |
| XQuAD ZH | 1190 | 335 | 346 | 325 | 328 | 324 | -1.85 |
| MLQA EN | 512 | 305 | 311 | 298 | 298 | 294 | -3.32 |
| MLQA ZH | 512 | 81 | 91 | 91 | 90 | 89 | -0.39 |
| Book entry | 1024 | 573 | 567 | 566 | 569 | 568 | 0.10 |
| Reversed forms | 1024 | 569 | 562 | 564 | 579 | 567 | 0.49 |
| Substituted forms | 1024 | 575 | 572 | 574 | 574 | 574 | 0.20 |
| Self-requested entry | 1024 | 2 | 3 | 13 | 12 | 14 | 1.07 |
| New marks EN | 464 | 294 | 304 | 310 | 310 | 308 | 0.86 |
| New marks ZH | 256 | 19 | 24 | 26 | 26 | 28 | 1.56 |

## Finding and using a page

With the illustrated entry present, Ahead returned both pictures in order on 940 of 1,024 requests. Only 568 replies included the right name and pronunciation as well as both pictures and an end. Starting with just the request, it retrieved the entry 17 times and gave 14 complete answers. Shared gave three. The 11 gains and zero losses give a paired interval of +0.29 to +2.05 percentage points, yet the success rate remains 1.37%. Detached and Displaced gave 13 and 12. The small increase does not isolate an effect of the aligned forecast.

For new marks the two picture assignments are pooled. A correct reply need not be correct on its changed counterpart. Blanking the question left 81 exact English replies and zero Chinese replies. Exchanging MLQA passages left two exact English replies and zero Chinese replies.

## What each model kept

Each test allowed a maximum loss of two percentage points against each reference writer. For this tolerance, Ahead met 12 of 14 against Shared and 11 of 14 against Address. Detached met 13 of 14 against Shared and 12 of 14 against Address. Displaced met 13 of 14 against Shared and 13 of 14 against Address. The [numerical report](result.json) gives all 28 decisions per continuation, the paired estimates by cluster and the negative controls.

## Generation on one RTX 4090 D

| Writer | Requests | Time, s | Board kJ |
|:---|---:|---:|---:|
| Detached | 15,280 | 269.3 | 30.61 |
| Displaced | 15,280 | 270.6 | 30.82 |
| Ahead | 15,280 | 269.0 | 30.75 |

Time sums generation and serialization across the five request sets. Board energy includes restoration and any other load on the device. The interpreter and subsequent CPU scoring run separately. The [release](freeze.json) binds all three sets of answers to [the original task roster](../../retention/freeze.json).

The three [readbacks](ahead-reading.json) record 977,501 cells for [Detached](detached-reading.json), 973,663 for [Displaced](displaced-reading.json) and 978,256 for Ahead. Ahead generated 174,414 cells and lifted 803,842 from visual sources. The interpreter left 7,113 without a spelling. An unnamed picture can still be correct. The prior writer remains in use. The aligned forecast failed both the language and task preservation requirements.

[Translation and stopping](../translation.md) · [Cost of training](../training.md) · [Earlier task results](../../retention/)
