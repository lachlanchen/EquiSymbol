# A matching line can still be the wrong answer

The [guided writer](../reading-glance/) wrote 157 answers for which every visible non-space mark could be linked to a page location under the [registered rule](protocol.md). Only 29 were exactly right after normalization. For the wide writer the corresponding count was 21 of 125. Both views agreed on 60 wrong answers, 34 of which had complete links in both views.

The alignment sums over increasing paths through the original site probabilities. Matches show where a shape may have come from. A warning is warranted even when the highlights cover every output cell. The compact reader's own, typically longer selection remains available alongside the linked marks.

| Response | Address F1 | With the next question's prior | Uniform prior | Complete links | Correct among these |
|---|---:|---:|---:|---:|---:|
| Wide | .219 | .178 | .155 | 125 | 21 |
| Guided | .279 | .234 | .218 | 157 | 29 |

The original page selection obtained .525 mean address F1 over the same 256 photographs. For guided replies the learned prior added .061 [.040, .084] over uniform and .045 [.025, .066] over another question. The gap to the original selection was −.246 [−.289, −.202]. The proposed address advantage therefore failed.

An answer rule chose guided 119 times, using support first and conditional mass for ties. It earned 43 normalized exact answers, below guided alone (46) and above wide (35). It lost three and gained none against guided. Computing both views and selecting took 676 s across the panel, compared with 294 s for guided and 378 s for wide on the separate timing convention of the [view experiment](../reading-glance/). The rule stays out of default decision making.

The original [1,536 traces](freeze.json) were frozen before this [grade](result.json). The [recount](recount.json) checks 1,792 sets of links including the compact selections and ten paired comparisons. Outputs, source crops and identifiers remain private.
