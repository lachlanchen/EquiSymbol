# How much of an answer should the reader rewrite?

A second pass can restore missing characters. In this trial it also removed enough correct characters to defeat most of the gain. After the same adaptation, the reader answered both questions in both print styles on **14 of 96 articles** when given the page and question alone and **10** when also shown a picture of its first answer. The four prespecified article comparisons and the earlier pilot all failed for the latter reader. No deployment change follows.

## Answering twice

We used the 96 Chinese articles in [the matched print experiment](../spacing-transfer/), with identical white space adjustments throughout. Two questions per article and two layouts per question give 384 first answers. The first instruction asked for the shortest matching span. Plane returned 197 nonempty strict fragments of the reference answer. Only 44 began at its first character. A writer limited to appending characters cannot repair any of the remaining 153.

The same Plane reader then saw the question again with a request for the complete span. A supplied draft was the reader's own emitted ink with its character labels removed. The control supplied the draft from the other question on the same article. The trained versions share a single rank-eight update learned on 649 separate articles, both layouts, with and without the first draft. They use neither a gold answer nor a target length at inference. All conditions start a new answer and require a natural stop and exact characters after whitespace removal.

| Reader | Grid /192 | Proportional /192 | Both layouts /192 | Whole article /96 | Strict fragment /384 | Earlier pilot /32 |
|---|---:|---:|---:|---:|---:|---:|
| Original |75|74|62|13|139| — |
| First reading |57|66|53|9|197|12|
| New instruction alone |58|67|54|8|183|14|
| New instruction and draft |57|63|52|10|199|12|
| Trained alone |74|75|66|14|148|11|
| **Trained and shown own draft** |65|63|57|10|182|9|
| Trained and shown other draft |69|68|62|13|137|11|

The proposed reader gained three articles and lost two relative to the first pass. Its gain of 1.04 percentage points had a paired 95% interval of −3.13 to +5.21. Against training alone it gained two and lost six (−4.17 points, −10.42 to +1.04). Against both the other draft and Original it gained four and lost seven (−3.13 points, −10.42 to +3.13 in each comparison). The 10,000 draws kept all four observations together. In a secondary comparison, training **without a draft at inference** gained seven and lost one relative to the same complete-answer instruction without training (+6.25 points, +1.04 to +12.50). This is a contrast against eight complete articles. The stronger earlier Original reader had thirteen.

On the separate, repeatedly used [pilot](../printed-language/), the proposed method answered both questions on 2/16 proportional articles, preserving six of eight previous answers and both grid successes. The two proportional erasures each scored zero. The new instruction alone scored 14/32, with 4/16 pairs, preserving all ten earlier successes. All three untrained Plane variants passed the pilot. The book continuation path is identical across conditions and retains the earlier five coherent long passages out of twelve. The trial gives no independent confirmation for these pilot results.

## What a rewrite could change

The [proof](theory.md) gives the maximum possible coverage with perfect writing after erasing at most a fixed number of trailing marks. Appending alone could solve at most 14 articles. Allowing four erasures raises that bound to 32 and eight to 53. The actual second pass solved three articles beyond the append-only limit. It repaired thirteen individual answers, including two interior fragments, but spoiled eight. The [release](result.json) includes the distribution of these changes for each print. These counts describe the room for a correction. They do not tell a reader which answer to change.

## Resources and audit

The model retains the 8,767,123,696-parameter Qwen3-VL-8B-Instruct body and Plane. Training changed 3,031,040 coefficients, with 5,192 lessons in 325 updates. One RTX 4090 D generated 3,172 first readings in 1,071.2 s, fitted the update in 1,249.3 s including loading and saving, and wrote 2,880 further answers in 1,226.4 s. The measured board intervals for those stages were 292.9, 364.8 and 327.0 kJ. The separate feasibility run took 34.9 s. The peak training allocation was 18.21 GiB. The extra reading carries a real cost.

[Registration](protocol.md) · [Method](method.md) · [Input checks](data.json) · [First pass](first.json) · [Re-entry](reentry.json) · [Preflight](trial.json) · [Fit](fit.json) · [Writing](write.json) · [Joint closure](sealed.json) · [Full comparison](result.json) · [Independent count](recount.json) · [Source](../../../research/answer_extent/)

The independent code rechecked 2,688 reserved outcomes, 1,152 pilot outcomes and 36 intervals. Exact answers, original page images and the experimental weights stay local. This study reused the development articles and never opened the protected DRCD test pool.
