# How much can a change of hand change the answer?

Reading the same language in a wider range of handwriting lifted exact answers from 16 to 73 of 512 compared with further training in print alone. The difference was 11.13 percentage points (95% interval 8.20 to 14.26). Predicting how the line would look in print reduced errors in transcription even further, yet yielded 69 correct answers. Only eight of the 73 successes with varied handwriting came from Long Cang.

[Design](protocol.md) · [Drawing bank](ink.json) · [Test pages](sheets.json) · [Initial check](preflight.json) · [Print](print.json) · [Hands](hands.json) · [Predict](predict.json) · [Restoration](restore.json) · [Calls](read.json) · [Joint seal](seal.json) · [Estimates](result.json) · [Checks](check.json)

## Same words, different drawings

A camera that read 191 of 192 lines in familiar print transcribed none of another 192 lines correctly in UKai. The texts of the two sets differed. To measure the effect on actual answers we kept the original passages and questions from the [two-question evaluation](../two-questions/) and changed the type of the Chinese pages. We rendered 128 pages in UKai and again in Long Cang. Among 31,268 characters per face we supplied a plain fallback for two and five characters respectively. The questions were typed. Wording and article selection are familiar from earlier measurements. The new comparison concerns the ability to read new forms of these passages.

[Pair](../paired-type/) makes a class decision in two coordinates and retains the original marks. We continued the same weights three times, exposing the camera to the same sequences in the same order. Each update used 24 existing English and 24 Chinese examples plus 48 Chinese lines set anew. Print used the plain face. Hands and Predict saw the same varied hands. Of 247,099 variant drawings, 142,345 occurred during training. The full atlas also contains 8,288 plain addresses. The presentations included 17,657,038 brush, 6,965,854 manuscript, 2,788,256 handwriting and 826,323 historical substitutions, with 9,511,265 plain characters. The [sources](../handwriting/character/sources.md) include GuanGeKai, NCCU, three brush fonts and the historical forms. Historical character labels supply shape variation here. Correctly recovering a modern word from such a line would not prove an interpretation of an inscription.

Predict also learned to predict features of the same line in plain print at hidden feature positions. Its teacher was the fixed starting reader. This is a supervised adaptation of [predictive masking](https://arxiv.org/abs/2301.08243) and uses an aligned [canonical rendering](https://arxiv.org/abs/1907.05577). Overlapping receptive fields can reveal part of each target. Only the camera with 2,019,774 parameters and the unchanged downstream reader are required at inference. All three fits used 32,768 updates on one RTX 4090 D. The board counter includes other activity on that device.

| Fit | Training-only parameters | Update time (s) | Peak allocated GiB | Board J |
|---|---:|---:|---:|---:|
| Print | 0 | 512.63 | 6.768 | 151,181 |
| Hands | 0 | 514.52 | 6.768 | 151,960 |
| Predict | 148,224 | 706.64 | 6.768 | 210,599 |

## Two questions on each page

| Camera | UKai | Long Cang | Both fonts pooled | Both questions | Other page | Earlier English | Earlier Chinese |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 14 | 0 | 14 | 1 | 0 | 326 | 170 |
| Print | 16 | 0 | 16 | 2 | 0 | 322 | 175 |
| Hands | 65 | 8 | 73 | 9 | 1 | 327 | 175 |
| Predict | 60 | 9 | 69 | 10 | 0 | 324 | 172 |

Each new face has 256 answers. Both questions counts pages with two exact answers out of 256. The remaining counts are exact answers out of 512 each, including requests the reader could not complete. The other-page control exchanges the passage within the new layouts and keeps the questions. Each session begins anew. Its second question can depend on the first.

| Camera on the two new faces | Completed | Mean F1 | Mean edits per 100 marks | Seconds per two questions, median |
|---|---:|---:|---:|---:|
| Original | 512 | 9.85 | 71.92 | 0.048 |
| Print | 512 | 11.60 | 68.10 | 0.047 |
| Hands | 512 | 31.33 | 23.59 | 0.043 |
| Predict | 512 | 31.36 | 22.12 | 0.043 |

| Difference on new faces | Exact gain (percentage points) | Edits saved per 100 marks |
|---|---:|---:|
| Hands minus Print | 11.13 (8.20 to 14.26) | 44.51 (43.48 to 45.50) |
| Predict minus Hands | -0.78 (-2.73 to 1.17) | 1.48 (1.02 to 1.93) |
| Hands minus Original | 11.52 (8.79 to 14.45) | 48.33 (47.35 to 49.26) |
| Predict minus Original | 10.74 (8.01 to 13.67) | 49.81 (48.84 to 50.75) |
| Predict minus Print | 10.35 (7.42 to 13.28) | 45.98 (44.96 to 46.99) |

Intervals use the 2.5 and 97.5 percentiles of 10,000 paired draws of whole documents. Each document retains both layouts and questions. There is no adjustment for testing several contrasts. The [independent calculation](check.json) covers 8,192 requests and 196 statistics. On the original layouts 512 of 512 archived sessions reproduced exactly.

## Line recognition and application

| Reader | Familiar, exact | Edits | UKai, exact | Edits |
|---|---:|---:|---:|---:|
| Original | 191 | 1 | 0 | 2233 |
| Print | 192 | 0 | 0 | 1954 |
| Hands | 186 | 8 | 39 | 394 |
| Predict | 188 | 4 | 41 | 359 |

Each group comprises 192 passage lines with 4,608 marks. These measurements concern complete strips. The [replay note](replay.md) explains the correction to the aggregate check before the question comparison.

Hands and Predict each passed the requirements against both continuing in a single print face and the original camera. The advantage of Predict over Hands in transcription did not extend to answers (−0.78 percentage points, interval −2.73 to 1.17). Under the original rule Hands qualifies for a separate CPU replay. The single exact answer to the displaced passage, the very low accuracy in the brush face and the loss of five fully correct familiar lines relative to Original all constrain its use. A correct transcription is only one step in locating, selecting and reproducing an answer.

## What carried over to the CPU?

The [one-core replay](delivery.json) of all 1,024 Hands sessions took 334 seconds in the two-question calls. All 2,048 turns produced answers. Of these, 1,910 matched in all inspected fields and 2,034 in the fields returned to a reader. In 13 replies the wording changed. In another the returned fields differed while the displayed wording stayed the same. These differences rule out interchangeable deployment under the [stated requirement](application.md).

| Source group | Turns | GPU exact | CPU exact | Different return | Different text |
|---|---:|---:|---:|---:|---:|
| English | 512 | 327 | 327 | 0 | 0 |
| Chinese, earlier | 512 | 175 | 174 | 4 | 4 |
| UKai | 256 | 65 | 65 | 3 | 2 |
| Long Cang | 256 | 8 | 8 | 4 | 4 |
| Exchanged | 512 | 1 | 1 | 3 | 3 |

Across all 14 affected sessions, [replacing the entire visual observation](attribution.md) with the saved GPU glyph stream, boxes and crops restored five returned records and left nine different. The same CPU language reader processed both turns in each trial. None of the matching replies changed under the substitution. These differences arise at more than one step. Aggregating can conceal them. The earlier Chinese group gained one exact answer and lost two. No score on the GPU was changed. [Device check](attribution.json) · [Source](../../../research/writing_hands/attribution.py)
