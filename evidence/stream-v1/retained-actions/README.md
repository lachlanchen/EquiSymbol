# Learning a second reading without losing the first

On 92 new pictured problems, one set of weights raised exact answers at both steps from **15 to 33**. On the earlier English test it scored 103 of 256, compared with 105 for the initial reader. With the other question’s first answer inserted instead, the final score fell from 41 to 26. This result applies to supplied two-step questions. Only three problems lacked structured relation cues.

[Comparison plan](protocol.md) · [Earlier reader](../return-value/) · [Previous two-page trial](../answer-bridge/) · [New measurements](result.json) · [Recount](check.json) · [Lean and numerical checks](law.md)

## An answer becomes part of a question

Give a trained reader one question and its supporting passage. Take the marks of its reply, insert them in a slot in a second question, and give it the next page. No answer key is available. The second page holds two passages shared with a partner problem. The exchange control uses the partner's actual answer in that same slot. Direct asks the original question using all three passages. We count a refusal or failure to form an input as a miss. Page selection and the two steps are supplied.

The original [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) development set yielded 111 compatible pairs after the [original exclusions](../answer-bridge/source.md). We set aside all 64 pairs used in the previous study. The renewed passage check removed one additional pair with an overlapping 47-character run. The remaining 46 pairs gave 92 problems, 460 picture placements and 414 distinct pictures. These are rendered passages and questions. The same material was also typed. In 89 problems a component prompt used the literal relation separator `>>`. The 3 others provide little evidence about ordinary conversational language. [Panel](panel.json)

## What changes during training

All readers have 26,678,215 trainable parameters. Incoming is the earlier bilingual reader. Separate is a prior continuation on 14,336 two-step training problems and a mix of earlier tasks. Preserve repeats its 10,668 updates in the same order from identical initial weights. On the 3,050 earlier batches we also penalize forward relative entropy from the incoming reader at four times unit weight. The teacher runs with gradients off. We penalize all valid paths including refusal. The other 7,618 batches contain no such term. The procedure is related to [Li and Hoiem](https://arxiv.org/abs/1606.09282), here with earlier rehearsal inputs available.

Two additional controls move one third of the way from Incoming towards the named endpoint in parameter space. Each runs a single model. The operation resembles [weight interpolation](https://arxiv.org/abs/2109.01903). We did not search over step sizes. [Training](preserve.json) · [Restores](weights.json) · [Implementation](../../../research/retained_actions/)

| Training on one 4090 D | Updates | Update time (s) | Full stage (s) | Peak allocated (GiB) | Board (kJ) |
|---|---:|---:|---:|---:|---:|
| Separate | 10,668 | 323.75 | 349.06 | 9.63 | 95.94 |
| Preserve | 10,668 | 353.74 | 380.77 | 9.74 | 104.08 |

Update time excludes setup and restoration. The cumulative board measurement spans the stage's recorded samples and includes any other board activity. It excludes host power. The reads on one CPU core took 797.6 s for both input types on the new panel and 1587.0 s for the earlier pictures across all five readers, with shared optics where possible. Keep outputs separate from time spent grading or checking bytes.

## Correct on both steps

| Input and reader | First | Final | Both | Exchanged | Direct | Final only | Changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Print · Incoming | 41 | 21 | 15 | 13 | 15 | 6 | 59 |
| Print · Separate | 67 | 53 | 40 | 37 | 44 | 13 | 42 |
| Print · Preserve | 68 | 53 | 41 | 37 | 44 | 12 | 42 |
| Print · ⅓ Preserve | 59 | 41 | 33 | 26 | 30 | 8 | 53 |
| Print · ⅓ Separate | 59 | 43 | 34 | 25 | 30 | 9 | 55 |
| Typed · Incoming | 42 | 20 | 15 | 13 | 16 | 5 | 60 |
| Typed · Separate | 69 | 54 | 41 | 38 | 46 | 13 | 41 |
| Typed · Preserve | 70 | 54 | 42 | 36 | 44 | 12 | 42 |
| Typed · ⅓ Preserve | 62 | 42 | 33 | 24 | 30 | 9 | 55 |
| Typed · ⅓ Separate | 61 | 44 | 34 | 23 | 30 | 10 | 57 |

Each row covers 92 problems. First and final record exact answers separately. Both requires both hits on the same problem. Final only counts a correct final answer after a wrong intermediate. Changed counts different glyph packets, including transitions into or out of refusal, after exchanging answers. Direct uses no intermediate slot.

| Reader | 1st reply | 2nd reply | Both on relation prompts | Both on others | Typed relations | Typed others |
|---|---:|---:|---:|---:|---:|---:|
| Incoming | 82 | 61 | 14 | 1 | 14 | 1 |
| Separate | 92 | 92 | 39 | 1 | 40 | 1 |
| Preserve | 92 | 92 | 40 | 1 | 41 | 1 |
| ⅓ Preserve | 89 | 81 | 32 | 1 | 32 | 1 |
| ⅓ Separate | 89 | 81 | 33 | 1 | 33 | 1 |

The first two columns count actual replies on the printed task, including wrong ones. The four columns to the right separate the 89 problems with structured cues and the 3 others. We compare against the normalized reference entity and final answer or its official aliases.

## Paired comparisons

| Contrast | Print gains / losses | Print pp [95%] | Print pp [adjusted] | Typed pp [95%] |
|---|---:|---:|---:|---:|
| Separate vs Incoming, both | 28 / 3 | 27.17 [17.39, 38.04] | 27.17 [15.22, 40.22] | 28.26 [18.48, 39.13] |
| Preserve vs Incoming, both | 28 / 2 | 28.26 [18.48, 39.13] | 28.26 [16.30, 41.30] | 29.35 [19.57, 40.22] |
| ⅓ Preserve vs Incoming, both | 19 / 1 | 19.57 [10.87, 28.26] | 19.57 [8.70, 30.43] | 19.57 [11.96, 28.26] |
| ⅓ Separate vs Incoming, both | 20 / 1 | 20.65 [11.96, 29.35] | 20.65 [9.78, 31.52] | 20.65 [11.96, 29.35] |
| Preserve vs Separate, both | 1 / 0 | 1.09 [0.00, 3.26] | 1.09 [0.00, 4.35] | 1.09 [0.00, 3.26] |
| ⅓ Preserve vs ⅓ Separate, both | 0 / 1 | −1.09 [−3.26, 0.00] | −1.09 [−4.35, 0.00] | −1.09 [−3.26, 0.00] |
| Incoming, final vs exchanged | 11 / 3 | 8.70 [1.09, 16.30] | 8.70 [0.00, 18.48] | 7.61 [0.00, 15.22] |
| Separate, final vs exchanged | 19 / 3 | 17.39 [7.61, 28.26] | 17.39 [4.35, 30.43] | 17.39 [7.61, 28.26] |
| Preserve, final vs exchanged | 19 / 3 | 17.39 [7.61, 28.26] | 17.39 [4.35, 30.43] | 19.57 [9.78, 30.43] |
| ⅓ Preserve, final vs exchanged | 15 / 0 | 16.30 [9.78, 23.91] | 16.30 [7.61, 26.09] | 19.57 [11.96, 28.26] |
| ⅓ Separate, final vs exchanged | 18 / 0 | 19.57 [11.96, 27.17] | 19.57 [10.87, 29.35] | 22.83 [15.22, 31.52] |
| Incoming, final vs direct | 13 / 7 | 6.52 [−3.26, 16.30] | 6.52 [−5.43, 18.48] | 4.35 [−5.43, 14.13] |
| Separate, final vs direct | 17 / 8 | 9.78 [−1.09, 20.65] | 9.78 [−3.26, 22.83] | 8.70 [−2.17, 19.57] |
| Preserve, final vs direct | 16 / 7 | 9.78 [0.00, 20.65] | 9.78 [−2.17, 22.83] | 10.87 [1.09, 21.74] |
| ⅓ Preserve, final vs direct | 21 / 10 | 11.96 [0.00, 23.91] | 11.96 [−2.17, 26.09] | 13.04 [1.09, 25.00] |
| ⅓ Separate, final vs direct | 23 / 10 | 14.13 [2.17, 26.09] | 14.13 [0.00, 29.35] | 15.22 [3.26, 27.17] |

Each difference is in percentage points. We drew the 46 whole pairs with replacement 10,000 times with PCG64 seed 30270422. The adjusted column uses the 0.8333 and 99.1667 percentiles for selection among three new candidates. Each candidate must pass both contrasts. Intervals describe sampling of pairs on this development screen, with the training run held fixed.

## Does it still read earlier pages?

| Earlier pictures | Questions | Incoming | Separate | Preserve | ⅓ Preserve | ⅓ Separate |
|---|---:|---:|---:|---:|---:|---:|
| English | 256 | 105 / 40 / 65 | 76 / 31 / 45 | 83 / 34 / 49 | 103 / 41 / 62 | 99 / 38 / 61 |
| Chinese | 248 | 189 / 80 / 109 | 190 / 83 / 107 | 189 / 85 / 104 | 187 / 81 / 106 | 187 / 81 / 106 |
| Values and calculations | 1,152 | 991 | 988 | 993 | 993 | 995 |

For English and Chinese the three entries are total correct, correct quotations and correct refusals. For calculation and reading of values the single entry counts exact numerical answers. The earlier groups are reused. These checks detect regressions and do not enlarge the fresh test.

Preserve gained seven English decisions over Separate. This recovered only part of the loss. At one third of the way towards the trained weights, both models met the retention requirements. The selected model made 41 correct English quotations and 62 correct refusals, compared with 40 and 65 for Incoming. A [question-level count after selection](transitions.json) found that the chosen reader kept 101 of 105 English successes, lost four and gained two. In Chinese it kept 186 of 189, lost three and gained one. On numerical questions it kept 987 of 991, lost four and gained six. In all, 11 earlier successes were lost and nine gained. The numerical group is more than twice as large as both language groups together.

| Model | Both | Exchange | English | Chinese | Numbers | English quotes | Chinese quotes | Meets all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Preserve | Yes | Yes | No | Yes | Yes | No | Yes | No |
| ⅓ Preserve | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| ⅓ Separate | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |

Both and Exchange require strictly positive adjusted lower limits on the printed task, for both steps against Incoming and for the final answer against exchange, respectively. The earlier checks allow a drop of at most three percentage points per group and demand at least 37 English and 77 Chinese quotations. The prescribed order is Preserve, then ⅓ Preserve, then ⅓ Separate. The [independent recount](check.json) reconstructs counts from the output packets and checks all 64 intervals.

**Study choice · ⅓ Preserve.** The prescribed order put ⅓ Preserve ahead of ⅓ Separate once the full Preserve fit failed. The corresponding point towards Separate answered both steps on one more printed problem. Its English total was four lower. These results support interpolating the weights here. They do not establish an additional two-step gain from the divergence penalty. Direct reading with ⅓ Preserve earned 30 final answers. The 11-answer advantage for carrying a reply has an ordinary paired interval touching zero and an adjusted interval spanning zero.

## How much can a forecast move?

The [decision radius](law.md) is the smallest forward relative entropy required to bring a rival level with the winner. A refusal has its own multiplier, determined by a separate script estimate. Moving within the radius preserves the class at fixed multipliers. Numerical classes merge different calculations of the same result. Quotations at different addresses remain distinct.

| Input | Used / drawn | Median radius (nats) | Above 0.0001 | Above 0.001 | Above 0.01 | Above 0.1 |
|---|---:|---:|---:|---:|---:|---:|
| English | 32 / 32 | 0.009646 | 32 | 29 | 16 | 8 |
| Numerical | 32 / 32 | 0.02405 | 32 | 31 | 30 | 0 |
| Chinese | 32 / 32 | 0.02168 | 31 | 31 | 25 | 13 |
| All | 96 / 96 | 0.02385 | 95 | 91 | 71 | 21 |

The [stability test](stability.md) uses the first 32 earlier pictures of each type. We checked 480 decisions with 384 comparisons to Incoming and no use of a reference key. Coverage uses a strict comparison and a 1e−9 nat numerical allowance.

| Alternative | Same class | Same strip or both decline | Fixed numbers | New witness | Script change | Route bound | Class bound | Route KL | Class KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate | 82 | 82 | 31 | 0 | 0 | 50 | 50 | 0.07133 | 0.07133 |
| Preserve | 83 | 83 | 31 | 0 | 0 | 53 | 53 | 0.03082 | 0.03081 |
| ⅓ Preserve | 93 | 93 | 30 | 0 | 0 | 73 | 73 | 0.003669 | 0.003669 |
| ⅓ Separate | 93 | 93 | 30 | 0 | 0 | 66 | 66 | 0.006785 | 0.006785 |

Each row compares 96 page and question combinations. The class includes refusal. Fixed numbers counts unchanged numerical results. New witness counts the subset where the model cited a different route. Bound columns count unchanged decisions certified from the observed divergence. A changed script receives no guarantee. KL columns report medians in nats. Across all four models the largest difference between the training factorization and the normalized double-precision action sum was 2.538e-5 nats. The constructed ties reproduced their costs within 0.00e+0 nats. [Measurements](radius.json)

With the chosen weights, 93 of 96 original decisions stayed the same. Comparing all actions certified 73 of these decisions. Comparing the pooled classes certified 73. None of the unchanged numbers switched its cited action. The bound concerns preservation, so it also protects wrong answers.

The first two checks stopped during calculation. On 5 of the 480 forecasts, the probability total before normalization missed one by at least 0.00004. Repeating only the quotation softmax in double precision explained this drift, with a maximum remaining error of 2.58e-7. The [rounding trace](roundoff.md) left the original forecasts intact. A separate [denominator check](quotient.md) found 472 raw scores outside a tolerance of 1e−10 when compared directly with the displayed probabilities. Accounting for the division already used when serving reduced the maximum error to 2.22e-16. Expanding and normalizing all actions changed the winning probability by less than 5.46e-5, with no change to the action or refusal.

## In the application

Run `ilm-follow` on the training workstation. [Follow the steps](../../../docs/glyphs.md#follow-an-english-quotation-with-the-adapted-reader) or open the [desktop and phone examples](../question-desk/second/). The [local handler](application.json) repeated 546 requests and 178 transfers on the original 92 problems in both forms. The other six first questions led to refusals. All records matched, including errors. In the eight authored checks, this reader gave seven complete two-step answers. It failed the typed Chinese lunar question that the usual bilingual reader answered correctly. The default remains `ilm-link`.
