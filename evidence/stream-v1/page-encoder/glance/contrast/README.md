# The question changed the scores more than the answers

A reader that can choose an answer even when its question is blank may be relying on the passage alone. We used the [same learned reader](../) to measure the contribution of the visible question to the probability of every possible answer. We then gave each address more or less weight according to how well it distinguished the question from a blank. **This kept both additional answer counts unchanged.** It cost one correct pair on the repeatedly used English articles. The deployed model continues to read once.

## Results on the original pages

Each cell counts exact replies. The bounded column uses \(p^2/(p+q)\), where \(p\) and \(q\) are the intact and blank-question probabilities for a whole legal interval. The unbounded column uses \(p^2/q\). The final column counts requests for which the intact winner was guaranteed to win under the bounded correction for every possible blank distribution. [Protocol and comparisons](design.md) · [Numerical record](result.json).

| Set | Questions | Single pass | Blank question | Bounded | Unbounded | Guaranteed |
|---|---:|---:|---:|---:|---:|---:|
| English, additional articles | 374 | 109 | 18 | 109 | 84 | 195 |
| Chinese, additional articles | 529 | 14 | 5 | 14 | 17 | 363 |
| English, two questions per article | 376 | 137 | 13 | 136 | 83 | 192 |
| Chinese, two questions per article | 650 | 22 | 3 | 22 | 27 | 473 |
| Arabic | 110 | 2 | 1 | 2 | 2 | 67 |
| German | 90 | 7 | 0 | 7 | 9 | 33 |
| Spanish | 96 | 5 | 0 | 6 | 3 | 30 |
| Hindi | 128 | 3 | 0 | 3 | 2 | 63 |
| Vietnamese | 106 | 6 | 2 | 6 | 4 | 43 |

On the additional English articles, two answers improved and two deteriorated. The first gain and loss in source order are requests 197 and 320, counting from zero. The difference was 0.0 percentage points with a paired 95% bootstrap interval of [−1.1, 1.1]. There were no exact-credit changes on the additional Chinese articles. On paired questions, both English answers were right on 25 of 188 articles after correction versus 26 before it, and both Chinese answers on 1 of 325 before and after. These are reanalysed articles. No reader was refitted.

The larger model still scored 196 and 49 on the additional English and Chinese sets. The other small readers did not all move together. The fixed-boundary reader went from 105 to 98 in English, the wider reader kept 117, and the reader trained without pretraining moved from 101 to 104. The corresponding changes in Chinese were 12 to 12, 20 to 19 and 16 to 16.

## A sharp bound on the effect of a second view

For **any** set of addresses, let the original probability be \(b\). Then the new probability lies between \(b^2\) and \(1-(1-b)^2\). To see this, put all possible control mass on the set. Cauchy–Schwarz gives at least \(b^2/(1+b)\) there before normalization. The complement has at most \(1-b\). Dividing these masses gives the lower bound. Applying it to the complement gives the other end. In particular total variation is at most \(1/4\). An intact distribution of (0.5, 0.5) and a control of (1, 0) attain the bound.

The [largest observed change](quarter.json) came close. On request 134 in the paired set, 89 intervals lost mass. Together they had 0.516833 of the original probability and 0.999827 of the blank-question probability. Their final mass was 0.267285, slightly above the lower bound 0.267117. The change was 0.249549. This is a bound on probability movement. Even a small change can reverse a close contest.

The [derivation of the early decision](correction.md) also explains when a second pass is unnecessary for the winner. The certificate covered 1,459 of 2,459 shifted-model requests. A short-circuit implementation would still require 3,459 passes versus the original 2,459. These counts do not measure latency.

[Lean event bound](../../../../../research/formal/StreamQuestionQuarter.lean) · [Six audited declarations](../../../theory/question_quarter.json) · [Empirical extremum replay](../../../../../research/check_question_quarter.py).

## Recount

We authenticated the selected matrix blocks against the [previous ledger](../freeze.json) and [sealed every choice](freeze.json) before joining the answers. The original visual addresses and both endpoint codes recovered 395,184 response cells across 21,478 new choices. The independent computation in probability space covered 10,739 pairs of distributions, including all four compact conditions and 903 large-reader checks. It verified all returned pixels, addresses and early decisions. The largest numerical discrepancy was \(3.06\times 10^{-15}\) or less. Both stages used one CPU core with zero swap, taking 126.9 and 139.6 seconds, including source and image checks. These are archive processing costs. Source wording and image copies remain local.

[Reconstruction](../../../../../research/contrast_glance.py) · [Independent recount](../../../../../research/grade_contrast_glance.py)
