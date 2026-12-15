# What the smaller reader learns from new Chinese pages

At fixed model size and number of updates, replacing repetitions with new questions raised exact answers from **72 to 258 out of 606** on pictured DRCD development passages. On a separate set of 705 Chinese MLQA questions the corresponding counts were 20 and 52. This contrast separates the value of new material from extra training time. It includes the benefit of training on traditional Chinese text from the same collection as the first benchmark.

## A controlled continuation

All three continuations start from the same 381,666-parameter [reader](../). Each takes 14,830 updates on 472,448 presentations, with exactly the same padded cell budget. [Replay](replay.json) repeats eligible CMRC pairs. [More](more.json) replaces 164,304 of those presentations with four passes over 20,538 distinct DRCD training questions in two prints. [Together](together.json) adds an agreement penalty on the full distribution of answer locations to More. The question stays fixed while the passage changes face and selected character forms. The [input audit](inputs.md) details the typefaces, substitutions and screen. The 40,566,178-parameter [earlier reader](../../questions/) had different supervision and no corresponding DRCD continuation.

Each prediction returns the actual image cells of a contiguous passage interval. An exact answer requires a valid address and the correct image at that address. Removing the question leaves the positions visible. No language model supplies an answer at inference.

| Questions | Number | Start | Replay | More | Together | Earlier large reader |
|---|---:|---:|---:|---:|---:|---:|
| DRCD, original |606|37|72|258|244|178|
| DRCD, alternate passage |606|2|7|52|69|104|
| DRCD, question removed |606|2|2|15|24|2|
| DRCD, original, screened passages |208|16|23|92|89|66|
| DRCD, original, screened articles |144|9|14|62|57|44|
| MLQA, Chinese |705|19|20|52|41|65|
| MLQA, English |498|141|145|149|154|251|
| Mixed print, Chinese |650|22|20|61|58|68|
| Mixed print, English |376|137|139|130|137|193|

Rows overlap. All 606 DRCD questions are on the development split, after source and length exclusions. The official test pool remains excluded. Earlier work used development data and some passages share long runs with pretraining. The screen retained 208 questions without a detected match on either print, of which 144 belong to 40 articles clear across all admitted passages. A clean screen cannot establish absence of paraphrases.

## The effect of changing the print

For More versus Replay, 95% paired article intervals were +26.48 to +34.98 percentage points on original DRCD and +2.55 to +6.52 on Chinese MLQA. Together clears the [planned Chinese comparisons](plan.md) against both prior controls. English preservation fails. On mixed English the same total of 137 hides 31 gains and 31 losses versus Start. Its interval of −4.26 to +4.26 points crosses the −3-point margin.

| Correct on both prints | Number | Start | Replay | More | Together | Earlier large reader |
|---|---:|---:|---:|---:|---:|---:|
| DRCD |606|0|5|41|59|94|
| MLQA, different Chinese forms |176|0|0|3|0|6|

Adding the penalty lowers mean squared Hellinger distance between the two DRCD location distributions from 0.7085 to 0.4739. The reader gives the same location twice on 82 pages instead of 44. But identical wrong locations rise from 12 to 31. The increase in two correct readings has a paired interval of +1.57 to +4.46 points here and −3.98 to 0.00 on the MLQA intervention. **Consistency fails the two-collection criterion.** The default reader stays unchanged. A correct extract does not establish free writing or discussion of the passage.

## Reproduction

On one RTX 4090 D the three continuations took 260.52, 249.63 and 248.92 seconds respectively, each with under 2 GiB of peak allocated GPU memory. The [full prediction run](freeze.json) took another 179.36 seconds. [Grading](result.json) checked 1,078,140,435 legal interval scores, 33,760 answers and 20,708 distinct reply images. The [ledger](grades.jsonl.gz) contains positions, image hashes and outcomes. Source text and full images remain local.

Run `python -m research.count_parallel_answers` in a copy without the existing [recount receipt](recount.json). The independent counter reconstructs 28 panels, 13 paired comparisons and 515 intervals using article multiplicities and the published ledger. Its largest interval discrepancy was below 1.2 × 10⁻¹⁶ in proportions. These intervals sample articles within fixed runs. They do not measure variation across training seeds.

The [source record](inputs.md) and [plan](plan.md) credit SQuAD, CMRC, MLQA and the [Delta Reading Comprehension Dataset](https://github.com/DRCKnowledgeTeam/DRCD), adapted from Wikipedia by Delta Electronics under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
