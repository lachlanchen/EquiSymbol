# Teaching the reader a new question without losing an old one

A reader of Chinese character questions improved from 365 to 424 complete illustrated replies out of 512 after continued training on inserted names and rehearsal with its former predictions. Most of that gain was also available from ordinary continuation, which scored 420. The reader still lost English word origins and often chose the wrong subject when the question named two. We kept the original default.

## Reading the answers

We [registered](plan.md) 32 new Chinese wordings on 256 previously studied families. Each family received two wordings. We repeated each question with the two requested periods exchanged. Half the wordings were shorter and did not explicitly request a tone. We required one throughout. All conditions used the same local library and the same compact, independently trained language model for the final answer. Each reader chose its own title. The spelling baseline generated the title one action at a time. The others picked a span from the input.

A complete illustrated answer requires the character, a matching Mandarin reading with tone, two original pictures in the requested order, valid text and a natural end. The citation column also requires a matching numbered source statement. A matching mnemonic counts as a cited hint. A literal match alone cannot establish a historical interpretation.

| Reader | Correct title | Complete | Complete after exchange | Complete in both orders | Complete and cited |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spelling | 301 | 250 | 258 | 227 | 223 |
| [Paired parent](../../) | 404 | 365 | 359 | 336 | 327 |
| [Ordinary continuation](../) | 480 | 420 | 421 | 382 | 380 |
| Equal weight average | 476 | 415 | 419 | 380 | 375 |
| Rehearsal with distillation | 484 | 424 | 423 | 385 | 384 |

Every column has 512 opportunities. The average uses the midpoint of the paired and ordinary networks. On the first order, distillation gained 63 replies and lost four relative to the parent. The gain of 11.52 percentage points had paired 95% intervals of 8.59 to 14.45 by family and 4.49 to 19.73 by wording. Relative to ordinary continuation it gained four and lost none. The corresponding intervals were 0.20 to 1.56 and 0 to 1.76 points. The wording comparison leaves the distinct benefit of distillation unresolved.

The [earlier writer](../../../) had trained on 151 of these families. Distillation yielded 246/302 complete first-order replies on those families and 178/210 on the writer's development families. These are new phrasings on earlier subjects. Across both orders the reader missed the entry 62 times. After a correct lookup, 45 replies missed the name or tone, 52 swapped the two pictures and 18 had another picture error. The result calls for work on the writer as well as the lookup.

## What the reader lost

The main regression check allows at most three percentage points lost relative to the paired parent in each named task. Four comparisons crossed that limit. Each row below has 128 cases. The final two rows overlap.

| Earlier task | Paired | Ordinary | Average | Distillation |
| --- | ---: | ---: | ---: | ---: |
| Return the replacement drawing in Chinese | 110 | 82 | 94 | 99 |
| Select the second subject | 104 | 83 | 110 | 82 |
| Select an English word for an origin question | 119 | 112 | 114 | 112 |
| Find the word in both languages | 118 | 112 | 114 | 112 |

On the [previous insertion questions](../selection.json) the new reader found 396 of 512 titles, compared with 420 after ordinary continuation. The gain on the new questions does not extend to every phrasing.

## Training and checks

The [329,522-parameter reader](../../../../../../research/train_stream_retention.py) took 21,856 updates on one RTX 4090 D. The first part of each alternating pair of batches used inserted names from the [earlier study](../training.md). The second part used earlier examples and both their labels and the paired parent's probabilities over the legal spans. The parent was frozen. At evaluation each condition used one reader. The [fit](fit.json) took 309.3 seconds including setup, with 4.28 GB peak allocation. The [generation run](freeze.json) took 1,586 seconds.

[Selection](selection.json) · [Measurements](measurements.json) · [Scores and intervals](result.json) · [Independent replay](verification.json)

The [independent implementation](../../../../../../research/verify_stream_retention.py) checked 397,095 input cells, 29,128 span choices and 12,516 repeated decisions. It recovered 5,120 logical replies from 1,662 physical generations when identical inputs shared an output. All 1,210 totals and 96 intervals agreed. Raw prompts, works and generated excerpts stay local.
