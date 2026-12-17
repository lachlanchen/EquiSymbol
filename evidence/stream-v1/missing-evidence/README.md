# Can a question predict the missing evidence?

[Design fixed before comparison](protocol.md) · [Training with intact supervision](early.json) · [Training with prediction](missing.json) · [Frozen outputs](freeze.json) · [Results](result.json) · [Code](../../../research/missing_evidence/)

**The hidden representation loss did not improve paired reading.** Missing minus Early averaged −0.10 percentage points on pages with both answers correct, with a paired 95% interval from −0.78 to +0.59. On clean pages the two readers both returned 314 exact spellings. On degraded pages both returned 316. The 65,536 extra training parameters disappear at inference.

## What the reader learns

Two questions can refer to the same printed page and require different evidence. We removed every occurrence of **both** answers from a second copy of the training page. Both questions saw the same holes, without any of the original layout features. The reader learned to predict a difference between two visual representations of the missing ink. Subtracting the two representations cancels a shared page bias. It leaves open the possibility that the questions, the lengths of the holes or other incidental cues predict the missing content.

The idea of predicting hidden representations comes from [I-JEPA](https://arxiv.org/abs/2301.08243). Here our own frozen visual encoder read the intact passage without the questions, and a 256 by 256 training matrix mapped the difference between the two question states to the difference between the two target regions. At evaluation we removed the matrix and the target pass. Both readers received intact pages. Qwen had no part in training or decoding their answers.

We trained each model for two passes over 335,002 supervised questions, including 45,842 pairs in each pass. Both allowed question features to change the input to a recurrent visual encoder with fixed weights. Both learned to locate answers and to distinguish the two assignments of the same evidence. Early evaluated the new prediction loss with zero weight. Missing added the prediction errors for pairs and divided their sum by the number of questions in the batch.

## Two questions on a page

We reused the 512 earlier [printed pages](../visual-reading/). Each collection contributed 128 documents with two questions apiece. Both questions required their own answers. Glyph input gives the individual marks already separated. The other two conditions start from encoded images without any boxes. For the small readers the Joint camera recovers mark boundaries. The visual reader can select any permitted span, with no list of candidate answers.

Counts are correct locations per collection out of 256, then locations out of 1,024, pages with both locations correct out of 512, location hits with the question erased and exact spellings. Scoring ignores whitespace here. Qwen3-VL-2B-Instruct supplies only text. Its Hits and Both columns count matching text. The Original arm uses the unadapted Joint reader for all comparisons here.

| Input | Reader | English news | English reviews | Chinese news | Chinese reviews | Hits | Both | Erased | Text |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glyph | original | 159 | 90 | 53 | 23 | 325 | 83 | 28 | — |
| glyph | ordinary | 162 | 93 | 61 | 33 | 349 | 84 | 93 | — |
| glyph | interaction | 162 | 93 | 62 | 33 | 350 | 85 | 95 | — |
| glyph | early | 164 | 90 | 60 | 32 | 346 | 86 | 98 | — |
| glyph | missing | 163 | 91 | 60 | 35 | 349 | 85 | 94 | — |
| clean | original | 152 | 76 | 62 | 24 | 314 | 65 | 27 | 287 |
| clean | qwen | 136 | 82 | 36 | 15 | 269 | 57 | — | — |
| clean | ordinary | 155 | 77 | 67 | 35 | 334 | 71 | 91 | 307 |
| clean | interaction | 155 | 79 | 67 | 36 | 337 | 73 | 91 | 311 |
| clean | early | 158 | 73 | 72 | 35 | 338 | 73 | 98 | 314 |
| clean | missing | 161 | 71 | 70 | 36 | 338 | 73 | 89 | 314 |
| jpeg | original | 156 | 83 | 58 | 26 | 323 | 71 | 35 | 294 |
| jpeg | qwen | 131 | 80 | 42 | 17 | 270 | 50 | — | — |
| jpeg | ordinary | 152 | 81 | 71 | 36 | 340 | 73 | 97 | 310 |
| jpeg | interaction | 151 | 79 | 70 | 36 | 336 | 73 | 97 | 306 |
| jpeg | early | 153 | 82 | 70 | 37 | 342 | 74 | 92 | 316 |
| jpeg | missing | 154 | 83 | 72 | 35 | 344 | 73 | 93 | 316 |

## Paired differences

Entries are first minus second in percentage points. Documents were resampled within collections 10,000 times, keeping both questions and both views of a document together. We gave equal weight to views and collections. Brackets give 95% percentile intervals. The four middle collection columns use individual answers. The final column omits four pretraining matches.

| First / second | Both | Individual | EN news | EN reviews | ZH news | ZH reviews | Both, 508 pages |
| --- | --- | --- | --- | --- | --- | --- | --- |
| missing/early | -0.10 [-0.78, 0.59] | 0.10 [-0.54, 0.73] | 0.78 | -0.20 | 0.00 | -0.20 | -0.10 [-0.79, 0.59] |
| early/original | 1.07 [-0.39, 2.54] | 2.10 [0.68, 3.52] | 0.59 | -0.78 | 4.30 | 4.30 | 1.09 [-0.38, 2.59] |
| early/ordinary | 0.29 [-0.68, 1.27] | 0.29 [-0.59, 1.17] | 0.78 | -0.59 | 0.78 | 0.20 | 0.30 [-0.69, 1.29] |
| early/interaction | 0.10 [-0.88, 1.07] | 0.34 [-0.49, 1.17] | 0.98 | -0.59 | 0.98 | 0.00 | 0.11 [-0.88, 1.09] |
| missing/original | 0.98 [-0.49, 2.44] | 2.20 [0.83, 3.61] | 1.37 | -0.98 | 4.30 | 4.10 | 1.00 [-0.48, 2.49] |
| missing/ordinary | 0.20 [-0.68, 1.07] | 0.39 [-0.49, 1.27] | 1.56 | -0.78 | 0.78 | 0.00 | 0.20 [-0.69, 1.19] |
| missing/interaction | 0.00 [-0.98, 0.98] | 0.44 [-0.44, 1.32] | 1.76 | -0.78 | 0.98 | -0.20 | 0.01 [-1.07, 0.99] |

## Costs

The measured intervals cover the additional training on one RTX 4090 D. The board counters also include any concurrent use. The energy figures exclude the host. These costs exclude the initial pretrained model, data preparation, trial and evaluation.

| Model | Updates | Trainable including predictor | Seconds | Board kJ | Peak device bytes |
| --- | --- | --- | --- | --- | --- |
| early | 20954 | 1663970 | 580.2 | 168.25 | 6912097280 |
| missing | 20954 | 1663970 | 584.1 | 169.48 | 6912097280 |

Each timed pass used the first 16 pages per collection with both questions. Each of the 128 serial queries started with the full encoded page. The table gives medians over three warm passes, median individual latency, and the ratio of pass medians. The last three columns give the weakest collection's paired lower limit in percentage points against the generator, for correct location, correct spelling and both together on the same request. An ink measurement compared with a text answer uses different endpoints. Only the spelling comparison measures the same output form.

| Print | Reader | Pass, s | Query, ms | Qwen pass, s | Pass ratio | Lower, ink | Lower, text | Lower, both criteria |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | early | 3.906 | 25.38 | 39.039 | 9.99 | -10.94 | -11.72 | -11.72 |
| jpeg | early | 4.106 | 28.17 | 37.173 | 9.05 | -6.25 | -8.20 | -8.20 |
| clean | missing | 4.795 | 34.26 | 39.039 | 8.14 | -11.72 | -12.89 | -12.89 |
| jpeg | missing | 5.058 | 33.89 | 37.173 | 7.35 | -5.86 | -7.81 | -7.81 |

The same dense inference program ran both continuations. Their measured wall times differ substantially despite identical architecture. We ran the two checkpoints sequentially, so these times cannot isolate an effect of training on latency. The [streamed optical computation](../alphabet-attention/) has its own measurements.

## Interpretation

Early gained 2.10 individual percentage points against Original, with a paired interval of 0.68 to 3.52. Its paired page gain was smaller and uncertain. The control without the question provides a caution. On clean pages Early still located 98 answers without the question, up from 27. This leaves considerable room to learn where an answer tends to occur independently of what is asked. Neither continuation passed the two-question decision. The weakest collection also missed the three-point quality margin against the external generator. These measurements establish neither a hundredfold gain at matched quality nor a general answer to whether prediction in latent space can help visual reading.

We keep the previous reader. The [next comparison](../grouped-reading/) changes the visual encoder itself and removes a long attention pass. A [separate test](../reading-confirmation/) reserves new pages for a single model chosen on earlier evidence.
