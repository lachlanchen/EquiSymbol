# How much can a 381,666-weight visual reader recover?

The reader answers by pointing at an interval of the original page. It reads a thumbnail of each cell, uses the question and all visible passage cells together, and returns the **original** pixels. This can preserve an unusual drawing even when the reader cannot name it. It cannot compose a reply that is missing from the page.

With **0.94% of the inference parameters** of the 40,566,178-weight visual reader (a 106.3-fold reduction), the compact model still uses the question. **Answer accuracy fell in both languages.** The larger model remains available. The [architecture](design.md), [visual learning](pretraining.md), [question training](learning.md) and [comparison rules](comparison.md) specify which model and checkpoints enter this comparison.

## A new question on each article

On the [additional MLQA articles](sources.md), 374 English and 529 Chinese questions fit. Their publishers' answer spellings were kept separate until both models had answered. Each article contributes one question. The compact model and the full reader received the same input pixels through their respective cameras. Erasing a question preserves its length. Intervals are paired 95% bootstrap estimates by article, in percentage points.

| Source | Full | Compact | Compact with question erased | Compact − full | Compact − erased |
|---|---:|---:|---:|---:|---:|
| English, 374 | 196 | 109 | 18 | −23.3 [−28.6, −17.9] | +24.3 [+19.5, +29.1] |
| Chinese, 529 | 49 | 14 | 5 | −6.6 [−9.3, −4.0] | +1.7 [+0.2, +3.4] |

The compact model recovered 20 English answers the full model missed and lost 107. The Chinese counts were 8 and 43. Neither lower bound clears the specified −3 point margin. Question erasure measures dependence on the question. It cannot establish that the chosen pixels express the right meaning.

## Two questions on the same passage

These are repeatedly used articles. The two numbers in each reader column are correct replies and articles with both replies correct. Each article contributes two questions. The three forms of printing reuse those questions.

| Language | Print | Questions | Full | Compact | Compact, erased |
|---|---|---:|---:|---:|---:|
| English | Mixed | 376 | 193 / 49 | 137 / 26 | 13 / 0 |
| English | Typed | 376 | 193 / 50 | 139 / 27 | — |
| English | Print | 376 | 197 / 52 | 117 / 21 | — |
| Chinese | Mixed | 650 | 68 / 4 | 22 / 1 | 3 / 0 |
| Chinese | Typed | 650 | 72 / 7 | 25 / 2 | — |
| Chinese | Print | 650 | 63 / 5 | 18 / 0 | — |

The mixed-page differences in single-question accuracy were −14.9 [−20.7, −9.3] points in English and −7.1 [−9.4, −4.8] in Chinese. Of 325 mixed Chinese passages, 304 had neither answer right with the compact reader.

## Did shifting, width or pretraining account for the difference?

Each column uses exactly the same original articles and targets as the primary comparison. Fixed keeps the four-cell boundaries still. Wide doubles the per-cell width. Direct starts the compact architecture at question training.

| Panel | Shifted | Fixed | Wide | Direct |
|---|---:|---:|---:|---:|
| Mixed English, 376 | 137 | 122 | 131 | 121 |
| Mixed Chinese, 650 | 22 | 26 | 24 | 21 |
| Additional English, 374 | 109 | 105 | 117 | 101 |
| Additional Chinese, 529 | 14 | 12 | 20 | 16 |

Pretraining improved the mixed English score over direct question training by 4.3 [+0.5, +8.0] points. On the additional English articles the difference was 2.1 [−1.9, +6.1]. On the additional articles every interval comparing shifted with fixed, wide or direct included zero in each language. Increasing the width alone did not close the observed gap to the full reader.

## Other scripts and unknown pictures

On 530 questions in five additional languages, the shifted and full counts were Arabic 2 and 2 of 110, German 7 and 4 of 90, Spanish 5 and 3 of 96, Hindi 3 and 0 of 128, and Vietnamese 6 and 7 of 106. The shifted reader never got both questions on the same article right in these five collections.

The [unnamed-picture check](../writing/transfer/) contains 180 two-question articles. The first denominator below includes overlength inputs as failures. The second counts requests within the shared capacity. Numerators are unchanged on restriction. The last column counts articles where both questions were right.

| Placement | Questions / within capacity | Articles / within capacity | Compact | Full | Both, compact / full |
|---|---:|---:|---:|---:|---:|
| Original words | 360 / 184 | 180 / 91 | 30 | 56 | 7 / 12 |
| Unnamed pictures | 360 / 188 | 180 / 93 | 3 | 18 | 0 / 2 |
| Pictures reversed | 360 / 188 | 180 / 93 | 4 | 21 | 0 / 6 |
| Same question correct at both placements | 360 / 188 | 180 / 93 | 3 | 13 | 0 / 1 |

The three robust compact successes were English questions. Selecting any interval of unknown images is possible by construction. Choosing the right one after moving it was rare. See [all measurements](result.json) for the separate languages and erased conditions.

## Evidence

The [frozen replies](freeze.json) cover 34,166 decisions, 722,183 returned cells and 1,143,571,478 legal interval scores. Reconstructing the selection and probabilities from the stored scores found zero tied maxima and a largest absolute probability discrepancy below 0.0000017. The [scorer](../../../../research/grade_stream_glance.py) authenticated the clips against the exact input cells before comparing with the labels. Two scorer invocations stopped before writing results, first on the command-line digest type and then on the location of the language field. The published run uses the original sealed predictions, the source manifest's language, and unchanged membership and grading. [Per-question grades](scores.jsonl.gz) contain no passage text.

## Can a CPU read it without a deep learning framework?

The [independent C++ implementation](../../../../radial/stream_glance_cpu.cpp) reproduced all **5,631** original compact selections and every byte of every answer on one core. For each request, the gap between the first and second original scores exceeded the full range of implementation differences on that request. This checks all 192,382,981 legal scores. The largest absolute logit change was 0.000157 rounded upwards. Confidence changed by at most 0.000023. There was no change in correctness. The [check](cpu/parity.json) includes [one record per input](cpu/checks.jsonl.gz). Other processors or pages can give different results.

## Speed depends on how the page arrives

On one CPU core, starting from **already separated pictures**, the small compiled reader returned an interval in 4.21 ms per question. That is 137.8 times the throughput of the 40.57-million-weight reader in its existing PyTorch implementation. With the passage already processed, the ratio fell to 39.9. Neither figure is a speedup at matched accuracy.

| Reader | Weights | CPU, new page (ms) | CPU, cached page (ms) | One RTX 4090 D, new page (ms) |
|---|---:|---:|---:|---:|
| Full page | 40,566,178 | 580.48 | 131.62 | 20.32 |
| Wide | 1,461,538 | 18.27 | 16.33 | 5.09 |
| Shifted | 381,666 | 8.55 | 7.79 | 5.51 |
| Shifted, compiled for AVX2 | 381,666 | 4.21 | 3.30 | — |

After one warm-up, each implementation answered the same 64 requests five times in rotating order. Each table entry divides the median time for a sweep by 64. The first 16 articles per language contributed two questions each. The timer ends with the selected original pictures and their address. It excludes layout analysis, text shaping, a verbal answer and optional reading of the letters. All 64 intervals reproduced each implementation’s frozen selections. The compiled reader’s 95th percentile for a new page was 7.28 ms. The direct PyTorch comparison gives 67.9× on CPU and 3.69× on GPU for the shifted model. The GPU counter accumulated 1,468 J across the combined run. It measures the whole board. See the [timing design](native.md), [CPU measurements](cost/cpu/result.json) and [GPU measurements](cost/cuda/result.json).

The compiled kernel added 41,272 bytes after a 1.25 s build. The reader weights occupied 1,580,176 bytes, compared with 162,337,723 for the full model. New CPU processes with precompiled code took 0.188 and 0.144 s for the first Chinese and English examples, respectively, compared with 2.974 and 2.290 s for the full reader. Peak resident memory was at most 55.8 MiB and 856.1 MiB, respectively, on these two inputs.

For a typed [English query](cost/cpu/solar/input.json), the small reader returned [“Moon”](cost/cpu/solar/native.png) and the full reader returned [“the Moon”](cost/cpu/solar/pages.png). On a [Chinese question about the Yangtze](cost/cpu/river/input.json), the full reader picked [东海](cost/cpu/river/pages.png). The small model picked [a longer clause about the river crossing the mainland](cost/cpu/river/native.png) that misses the answer. An exact implementation of a smaller reader can reproduce that error faithfully.
