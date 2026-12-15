# Do questions help more when other drawings compete for attention?

A page carries four unfamiliar drawings. Two occupy the answer sites. The other two do not answer either question. Each drawing visits each site exactly once. The reader must return one of these original pictures with the right start and end. Training specifically on pictures that replace entire answers helped on these familiar problems. **Adding competing drawings during training did not help consistently.**

## What the readers saw

The [two](two.json) and [four](four.json) readers used the same original 381,666-parameter checkpoint and 8,192 updates with 131,072 requests each. An intervention replaced each answer with one fresh training illustration. In Two, the illustrations exchanged places. Four also replaced two unrelated spans and moved distractors into both answer sites on the second view. In both conditions half of each batch retained ordinary text. We trained to minimize the largest loss among two assignments and two questions on each intervention. The [schedule](schedule.json) has 16,384 intervention packets, all with two eligible unmentioned sites available. The two readers saw 73,422,768 and 73,098,696 unpadded positions, respectively. Each took 121.6 seconds and 1,693,248,512 bytes of peak GPU allocation on one RTX 4090 D.

The [earlier model](../rotation/external/) used the same risk with a mixture of whole, partial and outside substitutions. Only the comparison of Two against Four was designed to isolate training with distractors. The added sites change both page layout and picture assignments. All measurements below reuse passages from previous experiments.

## Independently verified output

| Collection | Training | Correct | Blank question | Difference in counts | Both at one rotation | Complete pages | Unedited text |
|---|---|---:|---:|---:|---:|---:|---:|
| CJRC | Earlier mixture | 258 | 74 | 184 | 39 | 0 | 8 |
| | Two | 528 | 237 | 291 | 131 | 8 | 12 |
| | Four | 538 | 213 | 325 | 131 | 4 | 10 |
| | Denominator | 1,024 | 1,024 | 1,024 | 512 | 128 | 256 |
| DROP | Earlier mixture | 369 | 284 | 85 | 63 | 3 | 9 |
| | Two | 460 | 269 | 191 | 97 | 10 | 12 |
| | Four | 447 | 296 | 151 | 96 | 8 | 8 |
| | Denominator | 1,016 | 1,016 | 1,016 | 508 | 127 | 254 |

The difference subtracts successes with the question replaced by white cells of the same width. It can reflect both gains and losses. In Chinese case descriptions, Four increased this difference by 3.32 percentage points against Two (95% paired interval +0.59 to +6.05). In English DROP passages it reduced the difference by 3.94 points (−7.19 to −0.69). Without subtraction the corresponding intervals were −0.99 to +2.92 and −4.04 to +1.48 points. The 10,000 draws used 93 distinct CJRC headings and 127 DROP articles. Both new readers solved 2 of 8 trials on the single Quoref page, too few for an estimate.

In CJRC, Two returned a one-cell answer 916 times, up from 404 with the earlier mixture. Of 533 correct starts 528 ended correctly. Yet 237 requests still succeeded with the question erased. The higher count can partly reflect how likely these models are to stop after a single mark. Performance on ordinary text remains poor. The [joint decision](design.md) fails and neither reader replaces the general reader.

[Registration](jobs.json) · [Original output digests](freeze.json) · [Audit of all 9,216 outputs and 500,652,672 legal scores](verified.json) · [Results and intervals](result.json) · [Weights](../../../../../../models/glyph-stream/contest/)

## Build a pair from any visual page

A [challenge](../../../../../../radial/ilm/competition.py) takes a source, two questions, two answer spans and fresh drawings as `Glyph` objects. Supply zero or two further spans. All intervals include the start and exclude the end. They refer to the original glyph tape, so the same call accepts a segmented photo, tokens or mixed writing.

```python
from equisymbol.competition import challenge

case = challenge(model, source, questions, answers, marks, distractors=extra_sites)
for reply, correct in case.evaluate(model):
    print(reply.origin, correct)
batch = learner.prepare(case.pairs)
```

The two returned pairs are ordinary training examples for the [prediction learner](../../../../ilm/adapt/). Using them with its ordinary objective is a different experiment from the four-request maximum risk in [this trainer](../../../../../../research/train_ilm_contest.py). The labels specify the task during training or testing only. Ordinary inference does not require manually marking either answers or distractors.
