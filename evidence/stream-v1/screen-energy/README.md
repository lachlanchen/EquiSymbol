# Reading two images on one card

A small reader for short English quotations returned **543 exact answers in 768 trials**. Direct Qwen3-VL-8B-Instruct returned 267, Qwen3-VL-2B-Instruct 134. Each saw two pictures. The small reader also located the original print in 518 of its correct replies. On this workload its advantage over 8B was 16.29 points of word F1 and a factor of 9.75 in resident request time. These results describe answering from a pictured passage with a prompt fixed in advance. They leave open how well each model could reason, write freely, or read other kinds of documents.

[Design](protocol.md) · [Questions](source.json) · [Screens](render.json) · [All predictions fixed](closure.json) · [Statistics](result.json) · [Independent checks](check.json) · [Earlier attempt](attempt.md)

## Same page and same question

Each of 192 paragraphs from [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) came with its first two questions, each printed twice. All three readers received the same page PNG and question PNG on every call. The page was read anew, and neither earlier questions nor answer choices were available. Wikipedia contributed 96 paragraphs, Reddit 96 comments. We excluded previous questions, paragraphs and long shared substrings. The Wikipedia titles overlap the earlier evaluation. Prior exposure of the companion models to this public material is unknown.

| Reader | Nonempty and stopped | Exact | F1 | Wikipedia | Reddit | Both layouts | Both questions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lines | 760 | 543 | 81.71 | 83.17 | 80.24 | 265 | 195 |
| Qwen3-VL 2B | 728 | 134 | 37.76 | 42.31 | 33.21 | 43 | 19 |
| Qwen3-VL 8B | 763 | 267 | 65.42 | 60.75 | 70.08 | 100 | 53 |

The first two counts are out of 768 calls. F1 is word overlap out of 100 with the best publisher alternative. Both layouts counts questions answered exactly twice. Both questions counts printed pages on which both answers were exact. Each denominator is 384. Missing and capped responses earn zero. The Lines reader kept original marks along with its predicted glyphs. In 518 calls the answer was exact and the selected region reached 80% precision and recall of annotated nonspace character centres.

| Reader | First question on another page, exact / 192 | F1 there | F1 lost, paired 95% interval |
|---|---:|---:|---:|
| Lines | 0 | 0.42 | 82.78 (78.03 to 87.19) |
| Qwen3-VL 2B | 0 | 7.29 | 26.39 (21.63 to 31.37) |
| Qwen3-VL 8B | 0 | 3.84 | 62.51 (57.97 to 66.97) |

The displacement kept the question fixed and used the next different article or comment in the same collection, on narrow screens only. This checks dependence on the source. A change in the answer alone would not demonstrate comprehension.

## One active user on one RTX 4090 D

| Reader | Parameters | Peak allocated GiB | Load s | Resident s | Median ms | 95th ms | Board kJ | Exact/s | Exact/kJ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lines | 32,165,390 | 0.352 | 5.58 | 37.85 | 43.8 | 79.7 | 4.87 | 14.34 | 111.42 |
| Qwen3-VL 2B | 2,127,532,032 | 4.263 | 16.44 | 258.76 | 234.7 | 1141.5 | 50.82 | 0.52 | 2.64 |
| Qwen3-VL 8B | 8,767,123,696 | 16.784 | 42.15 | 368.93 | 391.8 | 1174.5 | 103.46 | 0.72 | 2.58 |

Resident time sums the 768 calls from PNG bytes in memory to the decoded answer, one request at a time, including input processing and device synchronization. For Lines this includes producing glyph packets. The board counter spans all these calls and intervening work. Restoring the weights, warming up, browser rendering, displacement and later scoring fall outside the interval. These are whole-board observations from one pass. They omit host and training costs. See the [native](lines.json), [2B](2b.json) and [8B](8b.json) runs for the boundaries.

Lines used a learned camera and a reader trained to select a short passage or one of eight answers. Its parameter count includes 1,983,104 for the line camera. The two general models used their released processors, a greedy continuation and the same request for the shortest exact quotation in the original language. We kept everything they wrote up to stopping, without stripping explanations. A 96-token ceiling left 40 answers unfinished for 2B and five for 8B. Lines had one unavailable request and seven other cases without a complete nonempty reading. The number of answers found literally in the page was 727, 373 and 706 for Lines, 2B and 8B. A longer quotation can be present and still miss what the question asks.

The registered lower limit for comparable F1 was −3 points. Paired estimates resampled all 48 Wikipedia article clusters and 96 individual Reddit comments within their collections 10,000 times and weighted the two collections equally.

| Comparison with Lines | F1 advantage of Lines, 95% interval | Resident time divided by Lines, 95% interval | Board energy divided by Lines |
|---|---:|---:|---:|
| 2B | 43.95 (39.00 to 48.91) | 6.84 (6.33 to 7.37) | 10.43 |
| 8B | 16.29 (11.80 to 20.88) | 9.75 (9.13 to 10.42) | 21.23 |

Both comparisons passed the accuracy and time tests. The 8B reader held 272.56 times as many parameters. That ratio does not imply the same saving in time, energy or training resources. Release-specific processing, answer length and the specialty of the compact reader all influence the comparison.

## What survived the repeat?

The first native pass failed when comparing coordinates after serialization. We kept the attempt, corrected the comparison and reran the entire acquisition before scoring. The [repeat check](../second-reader/result.json) found the same answer records on each of the 964 calls including four warm-up examples. All 4,391 distinct archived media entries agreed. After removing time, 419 complete traces were identical. This is a result about returned answers, without bitwise reproducibility of the entire computation.

An [independent implementation](../../../research/screen_energy/verify.py) checked all 2,880 measured returns and repeated 129 interval calculations. The maximum numerical drift was below 6 × 10⁻¹⁵. A [second-reader experiment](../second-reader/) then asked whether the small model could usefully seek help on difficult questions.
