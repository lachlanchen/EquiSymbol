# Predicting which site a question singles out

A picture can stand for an entire missing phrase. A reader has to choose that drawing among four, even if it cannot name any of them. We trained a visual predictor to recover the joint effect of two questions and two locations on the original page. **The training signals agreed, but the reader did not improve.** On repeated Chinese examples the new loss gained one correct answer out of 1,024. Erasing the questions gained three. On English DROP, the loss cost 14 answers out of 1,016.

[Protocol](protocol.md) · [Aligned views](alignment.json) · [Training schedule](jobs.json) · [Weights](../../../../models/glyph-stream/interactions/) · [Paired results](result.json)

## A prediction that ignores additive features

A training example has two questions about distinct spans on a page. Replace each span with a new drawing, then exchange the two drawings. A slowly updated teacher sees the original prose. Both student views try to predict the teacher's response to changing both the question and the location. There is no reference span, candidate list or teacher at inference.

For the mean state $h_{ij}$ of question $i$ at site $j$, measure

$$D(h)=h_{00}-h_{01}-h_{10}+h_{11}.$$

Adding a question vector, a site vector or both has no effect. The contribution of the interaction at the four sites is $D(h)/4$ with alternating signs. This is the two-by-two case of a [more general projection](grid/). It removes a nuisance component. It cannot ensure a rich prediction. For example, two networks that always set $h_{ij}=a_i+b_j+(-1)^{i+j} c v$ for any common unit vector $v$ and positive, example-dependent $c$ would agree perfectly on the interaction direction. Even a varying magnitude would then occupy just one direction. This is a mathematical limit on interpretation, not a claim that the two networks used that particular rule.

The experiment draws on [I-JEPA](https://arxiv.org/abs/2301.08243), [text-conditioned prediction](https://proceedings.mlr.press/v306/huang26z.html) and [VL-JEPA](https://arxiv.org/abs/2512.10942). Here the training target is a question-dependent change in the visual field. The teacher follows the reader with exponential decay 0.996. A separate 16,704-parameter projection operates before the four-term difference. The endpoint objective, starting parameters and examples are shared. Each of the four terminal readers has 381,666 parameters.

## What changed

A page gives two questions under each of four rotations. Both counts successes on both questions at a given rotation. Complete requires all eight. The last column uses the two ordinary text questions per page. Blank retains question length while removing the visible question and match features.

| Source | Training loss | Correct | Blank | Difference | Both | Complete | Text |
|---|---|---:|---:|---:|---:|---:|---:|
| CJRC | Detached | 510 | 234 | 276 | 118 | 7 | 11 |
| | Displaced | 519 | 229 | 290 | 124 | 6 | 10 |
| | Whole | 501 | 213 | 288 | 120 | 7 | 14 |
| | Interaction | 511 | 237 | 274 | 121 | 6 | 12 |
| | Denominator | 1,024 | 1,024 | 1,024 | 512 | 128 | 256 |
| DROP | Detached | 453 | 268 | 185 | 94 | 9 | 13 |
| | Displaced | 462 | 281 | 181 | 100 | 7 | 15 |
| | Whole | 461 | 265 | 196 | 103 | 9 | 9 |
| | Interaction | 439 | 277 | 162 | 90 | 7 | 14 |
| | Denominator | 1,016 | 1,016 | 1,016 | 508 | 127 | 254 |

Detached trains the projection but blocks its gradient to the reader. Displaced moves the teacher's two sites half a passage forward. Of 32,768 moved sites, 2,160 in 1,099 pairs still intersected one of the original spans. Whole matches each site vector directly. Interaction predicts the contrast.

The [original English roster](../../page-encoder/glance/swaps/rotation/external/) has 127 DROP pages and one Quoref page. The protocol's count of 128 for DROP includes that extra page in error. We retained the original collections separately. Quoref gave 3, 4, 2 and 3 of eight in table order, with 2, 3, 2 and 3 under erasure. No model got both questions right at every rotation or got either text question right there.

**Differences in percentage points** with 95% percentile intervals from 10,000 paired draws over 93 CJRC case headings or 127 DROP articles. Adjusted is the change in the intact-minus-blank score. All diagnostics reuse earlier material.

| Interaction relative to | CJRC | DROP |
|---|---:|---:|
| Detached, intact | +0.10 [−1.75, +1.92] | −1.38 [−3.35, +0.49] |
| Detached, adjusted | −0.20 [−2.50, +2.12] | −2.26 [−4.82, +0.20] |
| Displaced, adjusted | −1.56 [−3.63, +0.60] | −1.87 [−4.33, +0.59] |
| Whole, adjusted | −1.37 [−3.59, +0.97] | −3.35 [−5.91, −0.89] |
| Detached, ordinary text | +0.39 [−1.60, +2.40] | +0.39 [−1.18, +1.97] |

The registered improvement criteria fail in both languages. The intact and adjusted intervals against Detached include zero. Complete pages fell in both collections. Absolute ordinary text accuracy is low. There is no evidence here to replace the incumbent or to carry an auxiliary head into production.

## Training geometry and replication

Each RTX 4090 D run made 8,192 updates and 131,072 reader presentations. The diagnostics use the first 128 updates' examples after training. The target and projected columns give effective rank, the exponentiated entropy of normalized squared singular values after centering. All three diagnostic columns refer to the **original-site contrast** regardless of training objective.

| Run | Interaction cosine | Target rank | Projected rank | Fit seconds | Board kJ |
|---|---:|---:|---:|---:|---:|
| [Detached](detached.json) | 0.872 | 2.86 | 1.48 | 181.45 | 21.40 |
| [Displaced](displaced.json) | −0.805 | 3.07 | 1.68 | 184.11 | 21.63 |
| [Whole](whole.json) | 0.830 | 2.79 | 1.50 | 185.40 | 21.54 |
| [Interaction](interaction.json) | 0.883 | 3.02 | 1.79 | 190.76 | 22.23 |

The 64-coordinate projection concentrates variation in very few directions. Detached attains high cosine even though the auxiliary loss supplies no gradient to its reader. The board counter brackets restore through the final training update. It covers other board activity and excludes the host, subsequent diagnostics and evaluation. Peak allocated device memory was 2.99 GiB. All runs used zero swap.

The Detached reader was meant to reproduce [Two](../../page-encoder/glance/swaps/contest/). Its final parameters differ. Block summaries agreed through 512 steps on the shared training measures. Agreement then broke in the block ending at 640. No complete score array matched. Selected addresses were identical on 4,156 of 4,608 requests, with identical output ink on 4,166. The cause remains unresolved. Two scored 528 and 460 on the two intact panels, compared with 510 and 453 for Detached. The intervals above quantify variation across examples, **excluding variation across training runs**. The comparison uses the registered control trained in the same comparison throughout.

The [answer release](freeze.json) predates the reference join. [Independent replay](verified.json) checked every maximum and output address for 18,432 replies, 45,481 returned cells and 1,001,305,344 legal scores with no winning ties. A [separate reduction](recount.json) compared each serialized answer with its original target address, reproduced all 300 totals and all 36 intervals exactly. Private examples, images and full score arrays stay with their original records.

[Learning objective](../../../../radial/ilm/interaction.py) · [Training](../../../../research/train_ilm_interaction.py) · [Verification](../../../../research/check_ilm_interaction.py) · [Independent reduction](../../../../research/replay_ilm_interaction.py) · [Reusing visual features across questions](grid/reuse/)
