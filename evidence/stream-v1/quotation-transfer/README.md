# When a change of print changes an answer

[Design](protocol.md) · [Training](fit.json) · [Sealed outputs](freeze.json) · [Scores](result.json) · [Independent count](recount.json) · [Model and command](../../../models/glyph-stream/quotation-transfer/)

On **184 of 336 questions**, a reader trained on five presentations recovered the answer from the writer’s marks across three further print settings and two photographs. The reader trained on the original presentation recovered 120. The new reader gained 72 and lost eight. The paired improvement was **19.0 percentage points** (95% interval 14.6 to 23.8). Both readers use 25,858 parameters. The earlier writer, the photographs of the questions and all 1,344 replies were held fixed. A reply that never contained the answer still failed.

## What a question had to pass

Each question in the [short-answer experiment](../visible-answer/) was printed twice. Each photograph already had one answer from a run using the image directly (Photo) and another from a run choosing between the image, a transcription or both (Choice). We supplied each completed or incomplete reply to three small readers. The scoring rule requires the selected interval in **both** replies for a given input policy to be a correct, complete answer at legitimate boundaries. We kept capped and incorrect replies. All three new settings must pass for an all-three success. This tests the visual stability of an answer, with earlier exposure to the underlying questions.

All numbers in a triple use the same 112 questions. Read left to right as **Original / Prints / Predict**. The final column is the earlier task-independent rule, which received digital text. The rule needs no retraining or optical inference. It remains an important comparison where digital spelling is available.

| Input | Task | Unchanged | Serif | Mono | Slanted | Mixed | All three new | Digital rule |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Choice | English maths | 79 / 78 / 78 | 32 / 75 / 72 | 6 / 67 / 64 | 52 / 72 / 70 | 13 / 47 / 32 | 4 / 45 / 31 | 79 |
| Choice | Chinese maths | 78 / 78 / 78 | 67 / 75 / 74 | 43 / 66 / 72 | 71 / 72 / 75 | 50 / 49 / 44 | 36 / 45 / 42 | 78 |
| Choice | Science | 99 / 99 / 99 | 88 / 98 / 97 | 89 / 98 / 98 | 91 / 97 / 99 | 85 / 95 / 97 | 80 / 94 / 97 | 99 |
| Photo | English maths | 64 / 64 / 63 | 53 / 61 / 59 | 40 / 55 / 52 | 56 / 61 / 59 | 37 / 34 / 34 | 33 / 33 / 30 | 65 |
| Photo | Chinese maths | 39 / 39 / 39 | 33 / 37 / 37 | 16 / 34 / 32 | 30 / 37 / 33 | 17 / 23 / 16 | 11 / 23 / 12 | 39 |
| Photo | Science | 89 / 89 / 89 | 77 / 87 / 86 | 78 / 87 / 88 | 81 / 85 / 89 | 73 / 84 / 87 | 67 / 82 / 87 | 89 |

With Choice, Prints retained 255 of 336 on the original type against 256. The three paired lower bounds were −2.68, 0 and 0 percentage points, within the three-point tolerance. It improved the earlier Noto Serif stress result from 187 to 248. On Mono alone it rose from 138 to 231, on Slanted from 214 to 241 and on Mixed from 148 to 191. With Photo the all-three counts were 111, 138 and 129. The improvement from Original to Prints was 8.0 points (3.9 to 12.2). The intervals resample the same 112 questions within each of three collections, 10,000 draws, with equal weights across collections.

## Why the simpler update was retained

Original trained to maximise the total probability of all acceptable start and stop pairs. Prints kept that objective. It varied the typeface on each of the 2,573 teaching replies across 20 epochs, without adding examples, changing initialisation or taking extra updates. Predict followed the same schedule and also predicted a hidden state of the frozen original reader for each unmodified glyph. Both new readers passed the transfer criterion. On Choice the additional objective gave 170 all-three successes, gaining 12 and losing 26 against Prints. The difference was −4.2 points (−7.7 to −0.6). This compares one fixed auxiliary loss in this reader. It cannot settle the value of latent prediction for other tasks.

The additional tests used Ubuntu Mono Bold and Lato Italic with separate Chinese fallback fonts. Mixed alternated between them, displaced cells by up to a pixel and recoded each through JPEG at quality 55. These are generated variations of segmented type. The study did not photograph the answers with a camera. The compositor used the reply spelling to set type. It kept seven unidentified occurrences in their original form and left one missing character blank in each alternative setting, across 326,599 cells per setting. The learned selector receives anonymous image cells. It does not need a spelling, a question or an answer key.

## Cost and independent checks

One CPU core prepared the inputs in 51.86 seconds, formed teacher states in 0.72 seconds and fitted Prints and Predict in 26.07 and 26.54 seconds respectively. Each fit used 1,620 updates and 51,460 reply presentations. For Prints the 1,344 selections took 4.51 seconds on the native cells and 8.31 seconds on Mixed. These selection times exclude making a new print, packing the returned surface and generating the original answer. A change in visual quotation does not make the entire writer faster.

A second implementation restored all three sets of weights, checked every output interval against the archived glyphs and examined 369,908,665 intervals per reader in double precision. All 20,160 winning intervals and 144 paired intervals agreed. The maximum discrepancy in selected probability was below $1.91\times10^{-6}$. On the first run, the independent scorer rejected tuple keys after checking the predictions. The corrected [print and reader addresses](../../../tests/test_quotation_transfer_replay.py) were tested before repeating the independent count. The fitted states, original predictions and primary scores stayed fixed.
