# A smaller writer can anticipate a reply and still miss the page

[Learning rule and sources](protocol.md) · [Predictor](../../../research/reading_ahead/forecast.py) · [Assignment proof](assignment.md) · [All comparisons](result.json) · [Separate recount](recount.json)

The small update that predicted a future answer got both questions right on **77 of 256 passages**. Ordinary writing training at the same size got 76. Four passages improved and three regressed. The paired 95% interval spans −1.56 to +2.34 percentage points. Matching the larger update's count of 77 also concealed changes on 18 passages. Nine went each way. On illustrated entries, both smaller readers fell from 39 to 33 complete pairs out of 64.

## What the reader wrote

We gave both readers the same 3,271 requests. The primary view is the pictured request. Passage and entry scores require the complete answer to **both** questions on the page and a natural stop each time. Translation uses the mean sentence chrF2, on a scale from zero to one. This is a repeated development panel. The [earlier scores](../visual-dialogue/) were verified again on their original replies.

| Training | Passage pairs /256 | Entry pairs /64 | English to Chinese /178 | Chinese to English /251 |
|---|---:|---:|---:|---:|
| Frozen Qwen3-VL-2B-Instruct | 0 | 0 | .1787 | .4331 |
| Writing, rank 32 | 75 | 39 | .3281 | .4002 |
| Writing and prompt matching, rank 32 | 77 | 39 | .3306 | .4064 |
| Writing, rank 8 | 76 | 33 | .3231 | .3962 |
| Writing and answer prediction, rank 8 | 77 | 33 | .3242 | .3920 |

The small prediction reader answered 62 of 128 English passage pairs and 15 of 128 Chinese pairs. Of the individual pictured passage questions it answered 251 of 512. On entries it answered 82 of 128. Both small readers answered 18 of 24 pictured chart questions and 20 of 24 science questions. Across all views, the writing control reached the length cap 21 times and the prediction reader 20. The [joint replay](freeze.json) reconstructed every decision and stop. Recomputing from the five sets of 3,271 archived replies and the fixed references gave a maximum numerical difference of $3.34\times10^{-16}$ or less.

Against the rank-32 prompt update the small prediction reader lost 9.38 percentage points on complete entry pairs (95% interval −18.75 to −1.56). Its lower bound for the change in Chinese to English translation was −.0294, below the predeclared margin of −.02. Neither small reader met all retention criteria. Both are research checkpoints. The interactive default stays unchanged. Transfer to scanned pages has its [own decision](scans.md).

## Predicting a meaning before producing the marks

[The training bank](teacher.json) contains 29,837 distinct complete answers. A frozen language encoder read each answer without its question. At the last supplied position a two-layer map had to distinguish the corresponding direction from the other answer directions in the update. We changed 368 later input positions in a 16-request check and measured zero change in either the last prompt state or its forecast.

The [training log](forecast.jsonl.gz) shows 796 correct pair assignments in the first 1,024 pairs and 1,000 in the last 1,024. The [sufficient probability condition](assignment.md) held on 6 and 807 respectively. These are predictions on training examples and the head could choose among supplied directions. The reader had to produce its own answers on the development pages. The evidence for adding that prediction loss to the writer is inconclusive.

## What became smaller

Each rank-8 update has 1,556,480 parameters and occupies 6,234,000 bytes. The prediction arm adds 524,288 training parameters and needs a 244,687,008-byte bank while learning. Both go away for inference. Going from rank 32 to 8 cuts the **update** by 75%. Including the frozen 2,127,532,032-parameter body gives 2,133,757,952 versus 2,129,088,512 parameters, a **0.219%** saving before any optional detector.

Each fit ran for 2,048 steps over 32,768 questions. The measured costs below are for one RTX 4090 D. Both fits reuse the [existing frozen prefix](../visual-dialogue/prefix.json). Reuse requires the prefix files and their earlier computation. The board counter includes other board activity and preparation within the measured interval. It excludes host energy.

| Phase | Operation seconds | Peak allocated GB | Whole board kJ |
|---|---:|---:|---:|
| [Answer bank and checks](teacher.json) | 17.3 | 8.95 | 5.32 |
| [Writing control](small.json) | 524.8 | 8.88 | 143.52 |
| [Prediction fit](forecast.json) | 534.2 | 9.15 | 145.49 |
| [Control generation](replies/small.json) | 315.0 | 5.12 | 66.74 |
| [Prediction generation](replies/forecast.json) | 315.9 | 5.12 | 66.64 |

Generation used batches and cached input planes. The visible answers contained 123,996 and 123,087 glyphs, respectively. Neither the generation times nor the total parameter counts show a large efficiency gain.
