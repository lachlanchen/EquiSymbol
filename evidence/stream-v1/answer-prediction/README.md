# A small visual reader learns where an answer begins and ends

[Model weights](../../../models/glyph-stream/answer-prediction/) · [How the reader sees the page](protocol.md) · [Training objective](../../../research/answer_prediction/learning.py) · [Evaluation data](result.json)

On three development panels, predicting the appearance of an answer increased the mean exact score from **31.28% to 33.87%**. Moving the visual targets to different locations during training gave 31.94%. The advantage of using the right locations was 2.59 percentage points over ordinary supervision (95% interval 0.65 to 4.51) and 1.93 over displaced targets (0.10 to 3.77). Most of the gain came from DRCD, the traditional Chinese panel. These are repeated development sets. Resampling articles measures variation across articles for these trained models. We have one initialization per condition.

| Reader | Learned weights | MLQA English / 498 | MLQA Chinese / 705 | DRCD development / 606 | Mean of three rates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pages | 40,566,178 | 251 | 65 | 178 | 29.66% |
| More | 381,666 | 149 | 52 | 258 | 26.62% |
| Direct | 386,084 | 185 | 74 | 280 | 31.28% |
| Displaced | 386,084 | 197 | 71 | 280 | 31.94% |
| Predict | 386,084 | 194 | 66 | 323 | 33.87% |

A correct answer needs an accepted interval and its exact source pixels. Direct, Displaced and Predict see the same training pages in the same order. They differ only in whether, and where, the additional objective supplies a gradient. Pages and More are earlier systems trained on different schedules. In particular, Pages did not receive the additional DRCD questions. The English advantage of Pages remains large. Predict answered 57 fewer questions correctly (−11.45 points, interval −15.87 to −7.03). **The model uses roughly one weight for every 105 in Pages. It fails the specified three-point quality test on English.** The official DRCD test collection was excluded.

## Which information is used?

A moving target encoder and the reader receive different views during training. The target encoder sees intact pictures of the passage alone. Accepted locations select the training targets. At inference the reader sees a question and a passage, with no answer options or character names. It predicts a direction for each end of the answer. Those directions score the local visual keys alongside the ordinary boundary scores. The target network is absent.

Removing the two direction scores from the trained Predict reader reduced the mean exact rate from 33.87% to 30.36%. That 3.51-point difference (2.28 to 4.77) measures a change to inference with the same weights. Erasing the question reduced correct answers to 14, 5 and 17 respectively. Supplying it mattered, but getting two different facts from the same article remained difficult. With two questions and mixed typography, Predict got both right on **31 of 188 English and 3 of 325 Chinese pages**.

## What the measurements include

Each training course used 87,966 questions from three collections and 944,896 presentations in 29,660 optimizer steps on a single RTX 4090 D. The three [curves](curves/) agree on every block's number of examples, pairs, hidden sites and positions. Training took 454, 446 and 449 seconds for Direct, Displaced and Predict, respectively. Their allocation peaks were 2.61 GiB each. The corresponding whole-board energy changes were 110, 108 and 109 kJ. These exclude earlier visual pretraining and preparation.

[All 40,512 outputs](freeze.json) cover six scoring conditions per request. A [separate check](verified.json) recovered every returned strip and every winning address from 1,293,768,522 legal scores. No top score tied. Individual page content and complete candidate arrays stay outside this distribution.

## How fast is a single query?

The input here consists of separated RGBA glyphs. The timer includes the observation of those glyphs, selection and return of the original pixels. We took the first 16 requests in each panel and alternated model order over three passes. All 1,440 measured calls returned the exact saved answer. Multiple timings of one question count only once in the quality table.

| Processor | Pages, median | Predict, median | Predict, 95th percentile | Ratio of total times, Pages / Predict |
| --- | ---: | ---: | ---: | ---: |
| [One CPU core](time/cpu.json) | 649.05 ms | 13.97 ms | 34.06 ms | 38.26 |
| [RTX 4090 D](time/cuda.json) | 22.37 ms | 5.33 ms | 8.51 ms | 4.42 |

The ratios use summed wall time over the same requests. They fall short of a hundredfold gain. The earlier More reader was faster on CPU (7.44 ms median) with a lower average exact score. The best choice depends on the task and device.

[Changing the predicted appearance alone](capacity/) cannot repair at least 500 of 1,809 questions while the location scores and keys stay fixed. [Reading a full page image](transfer/) adds a camera and tests four other domains.
