# One question across two pages

On 192 printed English questions, the reader selected both the connecting fact and the final answer 83 times, up from 6 before training. It found 99 correct final answers after the transfer and 83 in a single reading of both pages. The majority requirement for **both answers** was 97. We kept the existing application reader.

[Study design](protocol.md) · [Original input counts](population.json) · [Training](carry.json) · [Joint closure](freeze.json) · [All outcomes](result.json) · [Recount](check.json) · [Read a second page](../../../equisymbol/carried_question.py)

## What crossed the page boundary?

Give the reader two relevant pages in order and one question. The first reading returns a strip of marks. The second receives those same marks, a blank and the first reading of the original question. The only connection is the visible input to the second reading. No external answer labels or hidden states pass to B. If the reader declines to write the first strip, the two-step reading stops. Every question stays in the denominator.

The exchange gives the second reading a different intermediate strip. The other two controls give the identical model either B and the question alone or both pages together with the question. We trained the single-pass and two-step tasks together. Sharing a model controls its size. The second reading still costs a second call.

| Question | Reader | N | A | B after A | Both | Swap | B alone | A + B | Final only | Changed | All four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2Wiki · print | Initial | 192 | 13 | 31 | 6 | 21 | 39 | 23 | 25 | 85 | 0 / 96 |
| 2Wiki · print | Carry | 192 | 138 | 99 | 83 | 28 | 81 | 83 | 16 | 150 | 18 / 96 |
| 2Wiki · typed | Initial | 192 | 17 | 33 | 8 | 25 | 43 | 24 | 25 | 101 | 1 / 96 |
| 2Wiki · typed | Carry | 192 | 149 | 103 | 89 | 28 | 81 | 81 | 14 | 151 | 20 / 96 |
| MuSiQue · 1 | Initial | 128 | 29 | 29 | 11 | 17 | 33 | 34 | 18 | 52 | 1 / 64 |
| MuSiQue · 1 | Carry | 128 | 97 | 86 | 67 | 51 | 69 | 73 | 19 | 62 | 20 / 64 |
| MuSiQue · 2 | Initial | 92 | 29 | 23 | 9 | 16 | 19 | 15 | 14 | 40 | 1 / 46 |
| MuSiQue · 2 | Carry | 92 | 62 | 60 | 45 | 39 | 44 | 46 | 15 | 45 | 12 / 46 |

Each pair has two different first pages and identical second-page pixels containing both answer passages. A and B after A count exact matches to the respective answers. Final only counts a correct final with a wrong intermediate. Changed includes missing packets when one of the readings fails. All four requires both steps on each of the two questions in a pair.

The gain in both answers on the main printed set was 40.10 percentage points, with a 95% paired interval of 32.81 to 47.40 points. Only 18 of 96 pairs were right on all four ordinary readings. A correct final answer alone hid a failed first reading 16 times in the trained reader.

| Contrast | Gains | Losses | Change (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| Both vs initial | 78 | 1 | 40.10 | 32.81 to 47.40 |
| First vs initial | 126 | 1 | 65.10 | 56.77 to 72.92 |
| Final vs initial | 78 | 10 | 35.42 | 26.56 to 43.75 |
| Direct vs initial | 66 | 6 | 31.25 | 23.44 to 39.06 |
| Final vs exchange | 77 | 6 | 36.98 | 28.65 to 45.31 |
| Final vs B alone | 33 | 15 | 9.38 | 2.60 to 16.15 |
| Final vs direct | 29 | 13 | 8.33 | 2.08 to 14.58 |
| Initial final vs exchange | 15 | 5 | 5.21 | 1.04 to 9.90 |
| Initial final vs B alone | 5 | 13 | −4.17 | −8.85 to 0.00 |
| Initial final vs direct | 24 | 16 | 4.17 | −3.13 to 10.94 |

The main contrasts concern printed 2Wiki pages. Intervals use 10,000 resamples of the 96 pairs with seed 30270424. A gain is correct in the left condition alone. These intervals describe the selected problems and this fit. The direct comparison uses a prespecified three-point margin for offering the additional reading option. We claim a gain only if its lower bound is positive.

Putting the intermediate answer on the second page helped by 8.33 points over reading both pages together. The paired interval was 2.08 to 14.58 points. Changing the intermediate strip while leaving the second page fixed changed 150 final packets. The [crossed readings](intervention.md) ask a stricter question. How often did both answers actually follow the fact conveyed by each strip?

## What was available for learning?

The main set uses [2WikiMultihopQA](https://aclanthology.org/2020.coling-main.580/). Its questions come from templates and its passages from English Wikipedia. Of 12,576 examples, 3,544 survived the initial checks. We selected 192 questions from 384 distinct article titles spanning 17 second relations. The intermediate spelling occurs on its own B passage in 150 questions. Titles were withheld. The training screen excludes those titles, repeated questions and normalized 47-character passage matches against this panel. The two [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) sets reuse earlier materials. This is their first comparison with the unsplit question supplied throughout.

We used 8,192 new training problems and 14,296 from MuSiQue. The course drops 20 previous training pairs at the fixed width limit. Three passes provided 202,392 supervised calls. For the second step during training, the reader received the annotated connecting marks. At evaluation it received the marks it actually wrote.

Starting from the same [bilingual weights](../return-value/), we updated all 26,678,215 parameters. The fit used 15,824 updates including 3,050 earlier batches with coefficient four on the [action divergence](../retained-actions/law.md). Both questions on B contributed their ordinary losses plus half a [paired assignment loss](../answer-bridge/protocol.md) per pair. Training took 506.1 s on one RTX 4090 D. The inference run took 2297.0 s on one CPU core, including input and reply handling. It evaluated two models with all controls.

[Restoring the fitted weights](numerics.md) reproduced every training log point and all twelve probe forecasts. Two of the 36 quotation windows exceeded the original single-precision mass tolerance of 0.00002. Holding the scores fixed and changing only the precision of log softmax reduced the maximum error to $7.8\times 10^{-15}$ with the same best address in every window. The reader retains its original precision. The [stop record](training-stop.json) documents the lost fit energy measurement. The board entry in [carry.json](carry.json) covers only the additional restore check.

| Set | Reader | Accepted A | Accepted B after A | Both finals in pair | Direct finals in pair |
|---|---:|---:|---:|---:|---:|
| 2Wiki · print | Initial | 140 | 102 | 5 | 1 |
| 2Wiki · print | Carry | 192 | 192 | 28 | 20 |
| 2Wiki · typed | Initial | 141 | 103 | 6 | 1 |
| 2Wiki · typed | Carry | 192 | 192 | 29 | 19 |
| MuSiQue · 1 | Initial | 86 | 62 | 6 | 4 |
| MuSiQue · 1 | Carry | 128 | 127 | 31 | 20 |
| MuSiQue · 2 | Initial | 72 | 48 | 2 | 0 |
| MuSiQue · 2 | Carry | 92 | 92 | 21 | 9 |

## Physical checks

| Set | Requested actions | Readings | Inserts | Inserted marks | Camera errors | Missing first answers | Rejected inserts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2Wiki · print | 1,920 | 1,816 | 664 | 10,140 | 0 | 104 | 0 |
| 2Wiki · typed | 1,920 | 1,818 | 666 | 10,190 | 0 | 102 | 0 |
| MuSiQue · 1 | 1,280 | 1,196 | 428 | 5,664 | 0 | 84 | 0 |
| MuSiQue · 2 | 920 | 880 | 328 | 4,528 | 0 | 40 | 0 |

The check covers 6,040 actions, including failed attempts, and 5,042 nonempty replies. We compared glyph images with their saved packets, reconstructed each insertion, rechecked selected addresses and independently recomputed 40 confidence intervals. The private records include the questions, source and answer images, reply packets and fitted weights. Public tables contain aggregates. The code uses no external language model.

The method assumes that someone has already found and ordered the two supporting pages. A and B can share names and other words. The comparison measures evidence transfer within the supplied sources. It leaves finding the pages, verifying an answer and explaining it in new language open. Both MuSiQue sets are repeat measurements. We are retaining the reader for research.
