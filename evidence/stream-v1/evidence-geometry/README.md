# Finding exact words on new prints

[Training](students.md) · [Development](development.md) · [Article selection](documents.md) · [Independent scores](result.json) · [Timing check](stability.json)

On two collections with enough independently enrolled documents, the six-layer Bound reader spelled **229 and 241 of 512** short answers. Qwen3-VL-2B-Instruct gave 98 and 111 on the same two printings. Bound reached the study's accuracy and parameter thresholds at **1/103.69 of Qwen's learned entry count**. Its full-pass speed ratios were **94.55 and 117.54**. The hundredfold speed criterion failed. The four-layer student lost accuracy. We keep Bound.

These results concern extractive reading. Bound selects a contiguous interval of at most 96 visual positions. Qwen received the original document picture and a request to return just the fragment. Qwen was a separately timed comparison and supplied no answers to the readers. Its capacity for unrestricted generation is outside this test. The readers use previously trained visual components and a multilingual initialization.

## Documents and questions

The [source plan](population.md), [screen](exposure.json) and [request inventory](requests.json) preceded model evaluation. We used [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) and [M2QA](https://github.com/UKPLab/m2qa). The screen covered the known reading questions, prior document keys, normalized runs of 47 characters and 9,258,002 visual training records. Exposure during external pretraining remains unknown. The 128 Reddit comments have no thread IDs, so correlation within a thread remains possible. The English Wikipedia edition contained only 48 titles before filtering. Only 37 qualified. The planned three-collection result remains ineligible under the minimum of 64 per collection. The [separate bilingual comparison](document-keys.md) of comments and Chinese stories was specified before eligibility screening. German probes transfer outside the two supervised languages.

We used two questions per article, each with a different answer. The second print changes the font and layout. For the two readers, Find means a match to the annotated visible positions. Spell means the entire spelling matches one of the annotated answers after removing whitespace. Both counts **articles** with two correct locations, with denominator half the question count. Qwen receives spelling credit only for a complete match and natural stop within its 96-token budget. All questions remain in the denominator.

| Collection | Print | Questions | Bound find | Spell | Both | Posterior find | Spell | Both | Qwen spell |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| English comments | Sans | 256 | 162 | 148 | 55 | 137 | 126 | 40 | 90 |
| English comments | Serif | 256 | 162 | 161 | 52 | 138 | 137 | 39 | 104 |
| Chinese fiction | Sans | 256 | 82 | 81 | 17 | 78 | 77 | 17 | 8 |
| Chinese fiction | Serif | 256 | 80 | 80 | 16 | 79 | 79 | 17 | 7 |
| English Wikipedia | Sans | 74 | 51 | 47 | 19 | 48 | 44 | 18 | 34 |
| English Wikipedia | Serif | 74 | 54 | 53 | 20 | 50 | 49 | 20 | 29 |
| German fiction | Sans | 128 | 11 | 8 | 1 | 6 | 5 | 0 | 7 |
| German fiction | Serif | 128 | 12 | 12 | 0 | 12 | 12 | 0 | 9 |

On Chinese stories, Bound spelled only about 31% of the requested answers. On German it spelled at most 12 of 128, and it located both answers together on at most one document. A positive comparison on the English and Chinese data provides no basis for a claim across languages.

## Removing visual evidence

Each difference in this section is in percentage points. Intervals give the 2.5th and 97.5th percentiles of 10,000 paired resamples of whole documents within collections. The first contrast compares spellings. Erased counts locations found by Bound with the content of the question removed. No page counts Qwen's exact answers with the question alone. Joint counts individual Bound replies with **both correct location and spelling**. The no-page control is shared across prints.

| Collection | Print | Bound minus Qwen [95% interval] | Erased | No page | Joint |
|---|---|---:|---:|---:|---:|
| English comments | Sans | 22.66 [14.84, 30.47] | 27 | 4 | 148 |
| English comments | Serif | 22.27 [14.06, 30.08] | 30 | 4 | 161 |
| Chinese fiction | Sans | 28.52 [22.66, 34.77] | 9 | 0 | 81 |
| Chinese fiction | Serif | 28.52 [22.66, 34.38] | 10 | 0 | 80 |
| English Wikipedia | Sans | 17.57 [4.05, 29.73] | 7 | 2 | 47 |
| English Wikipedia | Serif | 32.43 [17.57, 45.95] | 5 | 2 | 53 |
| German fiction | Sans | 0.78 [-3.91, 5.47] | 3 | 0 | 8 |
| German fiction | Serif | 2.34 [-3.13, 7.81] | 2 | 0 | 12 |

The next table gives equal weight to comments and Chinese stories. The first three columns subtract Bound from Posterior. The last two compare each system to its own ablation. The four-layer student missed the allowed losses against Bound. Its negative result does not isolate depth, since the two readers also differ in training.

| Print | Find | Spell | Both | Bound minus erased | Qwen minus no page |
|---|---:|---:|---:|---:|---:|
| Sans | -5.66 [-9.38, -2.15] | -5.08 [-8.59, -1.56] | -5.86 [-10.94, -1.17] | 40.63 [36.13, 45.12] | 18.36 [15.04, 21.68] |
| Serif | -4.88 [-8.79, -1.17] | -4.88 [-8.79, -1.17] | -4.69 [-9.38, 0.00] | 39.45 [35.16, 43.75] | 20.90 [17.38, 24.41] |

## Elapsed time on one RTX 4090 D

The [execution check](execution.json) chose Focus for Bound. All 3,080 development calls agreed on locations, spellings, cuts and answer pixels, with maximum absolute probability difference below 0.000001. On Posterior all 3,080 calls also agreed within tolerance, but only 766 of 768 repeats reproduced their first record. We therefore used ordinary inference for Posterior on the independent prints, as specified in the [execution plan](line-execution.md).

Each timed pass uses the first 16 qualifying documents in each of the two collections, with both questions, or 64 complete serial requests. Every request starts with the encoded page. The reply includes spelling for Bound and Posterior, and complete generation for Qwen. Columns give the median of three whole passes, the median and 95th percentile of the 192 request times, Qwen divided by each time, milliseconds per correct spelling over all three passes, and the number of repeated records that were identical. Questions, page images and outputs were not cached.

| Print | Method | Pass s | Median ms | P95 ms | Pass ratio | Median ratio | ms per correct | Identical |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sans | Bound | 0.2331 | 3.62 | 4.89 | 94.55 | 42.44 | 7.03 | 190/192 |
| Sans | Posterior | 0.2575 | 3.93 | 5.46 | 85.59 | 39.12 | 9.15 | 192/192 |
| Sans | Qwen | 22.0439 | 153.67 | 1111.74 | 1.00 | 1.00 | 1709.28 | 192/192 |
| Serif | Bound | 0.2072 | 3.26 | 4.19 | 117.54 | 60.90 | 5.98 | 192/192 |
| Serif | Posterior | 0.2621 | 3.82 | 6.16 | 92.93 | 51.97 | 7.82 | 192/192 |
| Serif | Qwen | 24.3512 | 198.55 | 1174.81 | 1.00 | 1.00 | 2515.90 | 192/192 |

[All timed records](stability.json) agree on the selected evidence, answer pixels and spelling. Two repeats for the same English comment and two for a German probe differed only in confidence, by at most 0.00000033. This fails the registered exact repeatability requirement. Qwen reached its output cap on 73 and 76 of 714 requests per print and 4 of 714 question-only controls. All 768 repeats of the timed Qwen requests were identical.

A [post hoc check](../../../research/evidence_geometry/stability.py) removes the ten capped replies among 64 timed questions on each print. The remaining full-pass ratios were **56.03 and 75.71**, and the individual medians were 38.61 and 50.86. Only nine and eight questions respectively had both Bound and Qwen correct. Restricted to those questions the ratios of pass times were 20.28 and 26.72. These small, outcome-selected comparisons illustrate the dependence on output length. They cannot replace the original sample or establish constant-quality cost across tasks.

### Collection clocks

Each cell gives the median of three complete 32-request passes in seconds, followed by the median and 95th percentile in milliseconds per question. Wikipedia and German do not contribute to the two-collection timings.

| Collection | Print | Bound | Posterior | Qwen |
|---|---|---:|---:|---:|
| en-reddit | sans | 0.112 / 3.64 / 5.44 | 0.139 / 4.22 / 8.19 | 5.333 / 116.80 / 421.67 |
| en-reddit | serif | 0.115 / 3.56 / 4.39 | 0.155 / 4.71 / 6.34 | 5.874 / 140.37 / 373.13 |
| en-wiki | sans | 0.137 / 4.07 / 5.14 | 0.151 / 4.46 / 6.35 | 7.051 / 114.69 / 897.95 |
| en-wiki | serif | 0.113 / 3.56 / 4.70 | 0.164 / 4.68 / 7.04 | 8.338 / 207.21 / 919.93 |
| zh-writing | sans | 0.121 / 3.58 / 4.58 | 0.119 / 3.58 / 4.62 | 16.030 / 349.63 / 1200.89 |
| zh-writing | serif | 0.092 / 2.88 / 3.51 | 0.098 / 3.04 / 4.01 | 18.477 / 448.63 / 1341.95 |
| de-writing | sans | 0.134 / 3.91 / 4.92 | 0.149 / 4.73 / 6.12 | 11.975 / 264.58 / 1075.12 |
| de-writing | serif | 0.109 / 3.52 / 4.06 | 0.133 / 4.27 / 6.00 | 12.075 / 247.60 / 1135.77 |

### Footprint and energy

| Method | Learned entries | Release bytes | Load s | Peak allocated device bytes |
|---|---:|---:|---:|---:|
| Bound | 20,519,132 | 106,595,628 | 3.892 | 317,796,864 |
| Posterior | 16,970,204 | 92,397,836 | 2.401 | 281,444,864 |
| Qwen | 2,127,532,032 | 4,266,647,442 | 1.195 | 4,430,269,440 |

Reader counts include the pen, camera, projection, line reader, spelling path and 3,145,728 discrete assignments. Reader files include the physical alphabet and fonts. Qwen files include weights, processor and release configuration. These totals exclude the runtime and system libraries. The package ratio against Bound is 40.03. Host cgroup peaks were 2,643,054,592 bytes for the shared two-reader process and 5,873,668,096 for the separate generator process. Neither used swap.

The reader process took 66.25 seconds and the generator process 872.33 seconds. The [native](fresh-freeze.json) and [generator](generator.json) board counters rose by 2.33 kJ for Bound, 2.22 kJ for Posterior and 169.21 kJ for Qwen over their respective collections and repeated calls. The readers made 2,856 original calls each including erased questions, the generator 2,142 including question-only prompts, with 768 timed repeats per system. These energy intervals differ in work and exclude host power. They do not establish an energy ratio at equal accuracy.
