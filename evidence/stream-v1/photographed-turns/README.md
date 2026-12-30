# Read the next question on the same page

Better recognition of the question accounted for most of the improvement. With the English conversation weights fixed, changing both cameras raised answer F1 from 77.73 to 79.26 on 1,200 follow-ups. In the crossed comparison, changing the question camera contributed **1.32 points** [0.36, 2.32] and changing the page camera contributed 0.22 [−0.19, 0.63]. The test uses simulated photographs. Evidence for handheld captures and unfamiliar handwriting remains open.

## Paired result

The [Motion reader](../turn-memory/) sees a passage and one question at a time. It carries the previous question and a distribution over page positions. It can quote one interval or choose one of eight short replies. The [line camera](../screen-energy/) supplies proposed glyphs alongside the original crops. All four combinations of cameras use the same learned language model. No large language model, reference transcript, supplied answer or manual cut enters these predictions.

| Passage | Question | First four turns, F1 | Follow-up F1 | Follow-up exact (%) |
|---|---|---:|---:|---:|
| Original | Original | 78.81 | 77.73 | 70.00 |
| Lines | Original | 79.20 | 77.96 | 70.04 |
| Original | Lines | 80.35 | 79.06 | 71.31 |
| Lines | Lines | 80.66 | 79.26 | 71.38 |
| Different story, Lines | Lines | 11.56 | 13.53 | 12.19 |
| Typed | Typed | 81.28 | 79.80 | 71.98 |

The table uses 400 [CoQA](https://stanfordnlp.github.io/coqa/) development stories, 80 per domain, studied previously in typed or clean forms. We printed all 400 stories and 1,600 questions with fixed font, tilt, colour and JPEG treatments. Each session owns its own four requests. The registered contrasts concern turns two to four, including failed readings as zero. Scores use the original multi-reference convention. Exact therefore need not yield an integer count when multiplied by the number of questions.

The joint change was +1.54 points [0.47, 2.63] with 42 gains and 27 losses. Averaging each camera's contribution over the other camera's two settings partitions that change. The interaction was −0.03 [−0.52, 0.47]. The matched story beat a different one from the same domain by 65.73 points [62.91, 68.40]. Typed input led by 0.54 [−0.36, 1.47]. These are percentile intervals from 10,000 paired story resamples within domains. The last interval does not establish equivalence.

Across the 1,600 turns, question edit distance fell from 960 to 274 over 34,940 normalized reference symbols. Passage edit distance rose from 7,115 to 7,197 over 473,755 symbols. The line reader returned 1,591 usable answers, of which 1,193 came on later turns. Its two image inputs qualify as an optional English reading mode under the [original rule](protocol.md).

## Reuse and cost

The other 100 stories repeat an earlier experiment. Those question pictures also show a printed instruction. Replaying the original reader reproduced the status, text, visible glyphs and packets on all 400 turns. The 300 later turns scored 55.36 with the original cameras, 67.64 with both changed, 68.66 with only the question camera changed and 73.74 with typed input. These different stories cannot isolate the effect of the instruction.

The added line camera has 1,983,104 parameters. Restoring the shared system and cameras took 3.35 s. A pass with the two line inputs over all 500 stories took 144.36 s. The six-condition run took 763.12 s on one RTX 4090 D and measured 68.66 kJ at the board, excluding host power. We retained the original question and page crops, proposals, stops and answer packets locally. The independent check covered 12,000 requests and 96 intervals.

[Sources](sources.json) · [Timing and weights](read.json) · [Pixel checks](seal.json) · [Scores](result.json) · [Independent check](check.json) · [Implementation](../../../research/photographed_turns/)
