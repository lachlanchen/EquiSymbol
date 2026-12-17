# Reading a second typeface on 512 new pages

[Plan](protocol.md) · [Enrollment](sources.json) · [Source overlaps](exposure.json) · [Physical answers](freeze.json) · [Generator](generator.json) · [Scores](result.json) · [Where misses persist](errors.json)

Joint located 314 of 1,024 answers on clean pages and 323 on compressed ones. Qwen matched 269 and 270 answer strings respectively. Paired advantages of 4.39 percentage points [1.27, 7.52] and 5.18 [2.15, 8.20] describe the four-collection mean. English reviews missed the required quality margin on both views. Even the better mean corresponds to fewer than one answer in three.

Each of 512 new documents supplies two questions. There are 128 documents per collection. English news and Amazon reviews come from [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html), Chinese news and reviews from [M2QA](https://github.com/UKPLab/m2qa). A model receives the question and whole page. The first view uses a new sans serif typeface. The second shrinks each dimension to two thirds, enlarges the result and compresses it as JPEG. These are controlled renderings. A [separate study](../document-reading/) deals with scans.

## A correct answer on the page

Local and [Joint](../visual-features/) use the same [Shared](../glyph-context/) language weights. Their line cameras differ. The reader selects an interval and returns the original ink. A correct interval covers all the visible marks in an accepted answer and no others. Qwen3-VL-2B-Instruct generates a string. It can match the visible answer without locating its occurrence. Neither reader sees an answer list.

| Input | English news | English reviews | Chinese news | Chinese reviews | Hits /1,024 | Both /512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local PNG | 144 | 72 | 53 | 23 | 292 | 63 |
| Joint PNG | 152 | 76 | 62 | 24 | 314 | 65 |
| Qwen PNG | 136 | 82 | 36 | 15 | 269 | 57 |
| Local JPEG | 145 | 62 | 46 | 26 | 279 | 59 |
| Joint JPEG | 156 | 83 | 58 | 26 | 323 | 71 |
| Qwen JPEG | 131 | 80 | 42 | 17 | 270 | 50 |
| Separated marks | 159 | 90 | 53 | 23 | 325 | 83 |
| Qwen question only | 5 | 2 | 4 | 0 | 11 | 1 |

Each percentage-point difference below is Joint minus Local. The interval uses 10,000 joint resamples of whole documents within collections. Four collections carry equal weight. Gains and losses count individual questions.

| View | English news | English reviews | Chinese news | Chinese reviews | Mean [95% interval] | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint PNG | 3.13 | 1.56 | 3.52 | 0.39 | 2.15 [0.00, 4.30] | 73 | 51 |
| Joint JPEG | 4.30 | 8.20 | 4.69 | 0.00 | 4.30 [2.25, 6.35] | 79 | 35 |

The new camera improved selection on JPEG pages. The clean-page interval has lower limit exactly zero. The rule required a positive limit for both views. The original camera therefore remains the default for this comparison. The cameras have different training data and architectures. Comparing them cannot attribute a gain to prediction of hidden visual states alone. In the [matched loss experiment](../visual-features/), Joint did not beat its two controls.

Clean minus compressed accuracy is -0.88 [-2.73, 0.98] points with Joint, 1.27 [-0.68, 3.22] with Local and -0.10 [-1.17, 0.98] with Qwen. Removing the four pages with a 47-character match to visual pretraining leaves 508 documents. Joint minus Local on those documents is 2.17 [0.01, 4.33] and 4.23 [2.16, 6.29] points respectively. Exposure through external pretraining remains unknown.

## What changes when the reader receives the right marks?

Each view has 180,988 visible characters. Edits count insertions, deletions and substitutions in their recovered sequence. Exact requires the correct source area. Strict also requires whitespace. Spelling measures the returned wording, even when it occurs more than once. The last column erases the question while keeping its length.

| Camera | Edits | Exact | Strict | Spelling | Exact and spelled | Erased exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint PNG | 1980 | 314 | 274 | 287 | 287 | 27 |
| Joint JPEG | 1436 | 323 | 297 | 294 | 294 | 35 |
| Local PNG | 9515 | 292 | 273 | 192 | 192 | 27 |
| Local JPEG | 11577 | 279 | 259 | 182 | 182 | 32 |

Requiring Joint to spell the answer as well leaves 287 clean answers and 294 compressed answers. Paired string-only differences against Qwen are +1.76 points [−1.37, 4.88] and +2.34 [−0.78, 5.37]. Both intervals include zero.

The following three columns partition every physical miss. The first means no interval among the proposed crops covers any acceptable answer. Among the remaining misses, the second counts questions the same reader gets right on separately supplied glyphs. The third counts those it still misses. Switching to supplied glyphs can also cost correct answers. Those losses appear separately.

| Camera | No interval | Recovered | Still missed | Lost after switch |
| --- | ---: | ---: | ---: | ---: |
| Joint PNG | 4 | 66 | 640 | 57 |
| Joint JPEG | 0 | 59 | 642 | 57 |
| Local PNG | 2 | 81 | 649 | 48 |
| Local JPEG | 14 | 73 | 658 | 32 |

On 640 clean-page questions Joint had an acceptable interval and still missed with both inputs. In 230 of those cases the complete visible sequence was recovered without an edit. The larger generator matched 90 of the 640 answers. Only four clean questions lacked a geometric witness. This distinction motivates [training on two different questions about the same page](../reading-transfer/training.md).

The [recount](../../../research/visual_reading/errors.py) uses the original ledger. Giving a separated stream changes boundaries, shape and spacing together. These descriptive transitions give no rule for choosing between outputs. The [printer correction](spacing.md) affected two thin spaces on one English page. [Checks](spacing-release.json) preserve the prior failure and verify the full page set.

## Size and elapsed time

Qwen gained 25.20 [22.66, 27.73] and 25.29 [22.75, 27.83] points over question alone. For a matched comparison, the lower interval limit against the generator must reach −3 points separately for every collection and view. Here are the eight lower limits for the physical answer on each camera.

| Camera | English news | English reviews | Chinese news | Chinese reviews |
| --- | ---: | ---: | ---: | ---: |
| Joint PNG | -1.17 | -9.77 | 5.08 | -0.78 |
| Joint JPEG | 3.13 | -6.25 | 0.78 | -0.78 |
| Local PNG | -4.69 | -11.33 | 0.78 | -1.17 |
| Local JPEG | -2.34 | -14.06 | -3.91 | -1.56 |

The complete Joint model has 21,156,826 learned parameters, including the writer and spelling path. Local has 20,732,233. Qwen has 2,127,532,032. The corresponding ratios are 100.56 and 102.62. The learned tensors used 84,627,304 bytes for Joint and 4,255,064,064 for Qwen, a factor of 50.28 because the stored precision differs. Joint also compares the page with 28,534 visual references. The reference features take 73,503,584 bytes and the bitmaps take 116,875,264. [Deployment](../visual-language/reuse.md) accounts separately for the software and fixed files.

Peak allocated GPU memory for Local, Joint and Qwen was 1087.4, 478.9, 4209.7 MiB respectively. The measured load times were 1.10, 5.34, 1.63 seconds in that order. These are recorded peaks and restores within the experiment. Local also handled the separated inputs. Qwen reached its generation cap on 64 clean queries and 52 compressed queries.

Each warm pass starts with encoded pages and typed questions, one at a time on the same RTX 4090 D and one host thread. Both questions from the first 16 documents per collection give 128 queries. We report the median of three complete passes. Individual times include spelling, plus decoding, transfers and synchronization. The ink column stops once the selected image is returned. All 2,304 repeats matched the original responses.

| Input | Hits /128 | Ink s | Full s | Median ms | 95th ms | Qwen time / full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local PNG | 41 | 5.559 | 5.563 | 42.50 | 63.19 | 7.02 |
| Joint PNG | 37 | 4.717 | 4.723 | 35.54 | 55.94 | 8.27 |
| Qwen PNG | 36 | — | 39.039 | 138.87 | 1087.82 | 1.00 |
| Local JPEG | 42 | 5.861 | 5.866 | 44.55 | 72.04 | 6.34 |
| Joint JPEG | 41 | 5.136 | 5.142 | 37.47 | 55.94 | 7.23 |
| Qwen JPEG | 36 | — | 37.173 | 136.54 | 1044.74 | 1.00 |

The generator has a long tail. The ratios of median individual query times to Joint are 3.91 and 3.64. The larger pass ratios include every slow answer. Neither camera meets the combined quality and hundredfold speed requirement. Results concern locating answers on these pages. Free generation and conversation require separate tests. Publisher passages, questions, answers and case records stay private. The linked aggregates and signatures identify the runs.
