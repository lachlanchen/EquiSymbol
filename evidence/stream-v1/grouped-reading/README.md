# Answering from groups of four marks

[Comparison](protocol.md) · [Predictions and costs](freeze.json) · [Outcomes](result.json) · [Training](../../../research/grouped_reading/train.py) · [Reader](../../../equisymbol/grouped_reading.py)

The smaller reader located **347 of 1,024 answers** on clean images and **351** on resized and compressed images. The original reader with the same camera located 314 and 323. The average gain was 2.98 percentage points (paired 95% interval 1.27 to 4.69). Both questions were answered correctly on 75 and 78 pages, up from 65 and 71. This more demanding measure improved by 1.66 points (−0.20 to 3.52). The paired criterion for changing the default failed.

## Where computation went

The control drops the last of two attention blocks that work across all 960 positions. Grouped spends part of the saving on rank-16 updates to four shorter visual blocks. These operate on groups of four consecutive glyphs. The middle blocks each carry the same update on both visits. One long pass remains for selecting exact boundaries. Each comparison started at the same trained weights, used the same 335,002 questions twice, and used the objective selected from the [concealed evidence comparison](../missing-evidence/). Early and the two new readers learned from answer locations and assignments without the extra prediction loss.

The whole model, including the drawing, spelling, line camera and writing paths, has 20,898,266 learned scalars. The deletion control has 20,378,074. Removing a block saved 778,752 and adding [low-rank updates](https://arxiv.org/abs/2106.09685) cost 520,192. With the original shared layer still available for writing, merging the updates for reading used an extra 49,807,360 bytes. The learned weights used 83,593,064 bytes. The visual reuse table requires separate storage. The parameter ratio to the 2,127,532,032-weight generator is 101.8. It says little about latency.

## Two questions on a page

We reused the 512 earlier [printed pages](../visual-reading/). Each collection contributed 128 documents with two questions apiece. Both questions required their own answers. Glyph input gives the individual marks already separated. The other two conditions start from encoded images without any boxes. The Joint camera recovers mark boundaries. The visual reader can select any permitted span, with no list of candidate answers.

Counts are correct locations per collection out of 256, then locations out of 1,024, pages with both locations correct out of 512, location hits with the question erased and exact spellings. Scoring ignores whitespace here. Qwen3-VL-2B-Instruct supplies only text. Its counts use text equality throughout.

| Input | Reader | English news | English reviews | Chinese news | Chinese reviews | Hits | Both | Erased | Text |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glyph | original | 159 | 90 | 53 | 23 | 325 | 83 | 28 | — |
| glyph | ordinary | 162 | 93 | 61 | 33 | 349 | 84 | 93 | — |
| glyph | interaction | 162 | 93 | 62 | 33 | 350 | 85 | 95 | — |
| glyph | early | 164 | 90 | 60 | 32 | 346 | 86 | 98 | — |
| glyph | missing | 163 | 91 | 60 | 35 | 349 | 85 | 94 | — |
| glyph | deletion | 162 | 90 | 62 | 38 | 352 | 83 | 82 | — |
| glyph | grouped | 164 | 93 | 73 | 38 | 368 | 90 | 96 | — |
| clean | original | 152 | 76 | 62 | 24 | 314 | 65 | 27 | 287 |
| clean | qwen | 136 | 82 | 36 | 15 | 269 | 57 | — | — |
| clean | ordinary | 155 | 77 | 67 | 35 | 334 | 71 | 91 | 307 |
| clean | interaction | 155 | 79 | 67 | 36 | 337 | 73 | 91 | 311 |
| clean | early | 158 | 73 | 72 | 35 | 338 | 73 | 98 | 314 |
| clean | missing | 161 | 71 | 70 | 36 | 338 | 73 | 89 | 314 |
| clean | deletion | 156 | 68 | 68 | 38 | 330 | 69 | 84 | 306 |
| clean | grouped | 153 | 84 | 71 | 39 | 347 | 75 | 94 | 324 |
| jpeg | original | 156 | 83 | 58 | 26 | 323 | 71 | 35 | 294 |
| jpeg | qwen | 131 | 80 | 42 | 17 | 270 | 50 | — | — |
| jpeg | ordinary | 152 | 81 | 71 | 36 | 340 | 73 | 97 | 310 |
| jpeg | interaction | 151 | 79 | 70 | 36 | 336 | 73 | 97 | 306 |
| jpeg | early | 153 | 82 | 70 | 37 | 342 | 74 | 92 | 316 |
| jpeg | missing | 154 | 83 | 72 | 35 | 344 | 73 | 93 | 316 |
| jpeg | deletion | 150 | 81 | 71 | 40 | 342 | 73 | 86 | 316 |
| jpeg | grouped | 157 | 86 | 68 | 40 | 351 | 78 | 94 | 322 |

## Paired differences

Entries are first minus second in percentage points. Documents were resampled within collections 10,000 times, keeping both questions and both views of a document together. We gave equal weight to views and collections. Brackets give 95% percentile intervals. The four middle collection columns use individual answers. The final column omits four pretraining matches.

| First / second | Both | Individual | EN news | EN reviews | ZH news | ZH reviews | Both, 508 pages |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grouped/deletion | 1.07 [-0.59, 2.83] | 1.27 [-0.24, 2.83] | 0.78 | 4.10 | 0.00 | 0.20 | 1.08 [-0.61, 2.84] |
| deletion/original | 0.59 [-0.88, 2.05] | 1.71 [0.39, 3.08] | -0.39 | -1.95 | 3.71 | 5.47 | 0.60 [-0.88, 2.08] |
| deletion/ordinary | -0.20 [-1.46, 1.07] | -0.10 [-1.37, 1.22] | -0.20 | -1.76 | 0.20 | 1.37 | -0.19 [-1.48, 1.09] |
| deletion/interaction | -0.39 [-1.76, 0.88] | -0.05 [-1.32, 1.27] | 0.00 | -1.76 | 0.39 | 1.17 | -0.39 [-1.77, 0.98] |
| deletion/early | -0.49 [-1.76, 0.78] | -0.39 [-1.61, 0.78] | -0.98 | -1.17 | -0.59 | 1.17 | -0.49 [-1.78, 0.79] |
| deletion/missing | -0.39 [-1.56, 0.78] | -0.49 [-1.66, 0.68] | -1.76 | -0.98 | -0.59 | 1.37 | -0.40 [-1.58, 0.79] |
| grouped/original | 1.66 [-0.20, 3.52] | 2.98 [1.27, 4.69] | 0.39 | 2.15 | 3.71 | 5.66 | 1.68 [-0.20, 3.55] |
| grouped/ordinary | 0.88 [-0.68, 2.54] | 1.17 [-0.29, 2.64] | 0.59 | 2.34 | 0.20 | 1.56 | 0.88 [-0.69, 2.55] |
| grouped/interaction | 0.68 [-0.98, 2.34] | 1.22 [-0.24, 2.73] | 0.78 | 2.34 | 0.39 | 1.37 | 0.69 [-0.98, 2.37] |
| grouped/early | 0.59 [-1.07, 2.44] | 0.88 [-0.59, 2.39] | -0.20 | 2.93 | -0.59 | 1.37 | 0.58 [-1.19, 2.36] |
| grouped/missing | 0.68 [-0.98, 2.44] | 0.78 [-0.73, 2.34] | -0.98 | 3.13 | -0.59 | 1.56 | 0.68 [-1.01, 2.45] |

## Costs

The measured intervals cover the additional training on one RTX 4090 D. The board counters also include any concurrent use. The energy figures exclude the host. These costs exclude the initial pretrained model, data preparation, trial and evaluation.

| Model | Updates | Trainable | Seconds | Board kJ | Peak device bytes |
| --- | --- | --- | --- | --- | --- |
| deletion | 20954 | 819682 | 396.1 | 110.18 | 6520140288 |
| grouped | 20954 | 1339874 | 479.4 | 133.62 | 6741434880 |

Each timed pass used the first 16 pages per collection with both questions. Each of the 128 serial queries started with the full encoded page. The table gives medians over three warm passes, median individual latency, and the ratio of pass medians. The last three columns give the weakest collection's paired lower limit in percentage points against the generator, for correct location, correct spelling and both together on the same request. An ink measurement compared with a text answer uses different endpoints. Only the spelling comparison measures the same output form.

| Print | Reader | Pass, s | Query, ms | Qwen pass, s | Pass ratio | Lower, ink | Lower, text | Lower, both criteria |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | deletion | 4.299 | 30.07 | 39.039 | 9.08 | -12.89 | -14.45 | -14.45 |
| jpeg | deletion | 4.432 | 31.40 | 37.173 | 8.39 | -6.64 | -8.20 | -8.20 |
| clean | grouped | 4.190 | 29.56 | 39.039 | 9.32 | -6.64 | -8.20 | -8.20 |
| jpeg | grouped | 4.000 | 25.52 | 37.173 | 9.29 | -4.31 | -6.25 | -6.25 |

## Decision

Against Early, Grouped gained 0.59 points for getting both answers right (−1.07 to 2.44). On clean images Grouped took 4.190 seconds against 3.906 for Early. With compression it took 4.000 seconds against 4.106. Thus it missed both the paired accuracy requirement and the requirement to run at least as fast on both views. With the question erased it still found 94 of 1,024 answers on each view. A useful test of question understanding therefore needs to distinguish a correct span from a feature of the passage that often attracts an answer.

These measurements use the ordinary visual path. They do not transfer the speed of a different [streamed execution](../alphabet-attention/). The weakest spelling comparison against Qwen missed the three-point margin on both views. The [independent validation](../reading-confirmation/) keeps its previously chosen reader. The [next training comparison](../question-change/protocol.md) targets the change in evidence when a second question is asked about the same page.
