# Choosing an answer from pictured text

[Hypotheses](protocol.md) · [Architecture and fitting](methods.md) · [Changes in restoration](training.md) · [Word and image targets](sensitivity.md) · [Earlier pooled model](../pooled-reader/)

The 16.38 million weight Shared reader located the exact answer to 397 of 606 Chinese DRCD development questions. The larger Pages reader located 178. On English MLQA they answered 235 and 251. The equal-weight average over three collections rose by 13.76 percentage points. Pages and Shared differ in model design, training data and supervision. Three comparisons at fixed size and training exposure found **no clear advantage of predicting the common visual and linguistic features**. Every interval for that advantage included zero. Text alone had the highest mean among the four matched readers.

## Evidence from supplied glyphs

[All scores](result.json) · [Verified outputs](verified.json) · [Question outcomes](grades.jsonl.gz) · [Timing on one CPU core](time/cpu.json) · [Timing on one GPU](time/cuda.json)

All readers selected continuous spans from the original glyph stream. Each primary column counts exact intervals. The mean gives equal weight to each collection. The last two columns show shared minus that row in percentage points with 95% intervals from 10,000 paired draws by article. These are the three primary panels from earlier experiments. Secondary views and overlapping subsets are reported separately.

| Reader | English MLQA /498 | Chinese MLQA /705 | DRCD development /606 | Mean % | Difference | Interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | 232 | 114 | 382 | 41.93 | 1.50 | [-0.14, 3.14] |
| shared | 235 | 124 | 397 | 43.43 | — | — |
| shifted | 233 | 115 | 396 | 42.82 | 0.61 | [-0.95, 2.19] |
| text | 243 | 116 | 401 | 43.81 | -0.38 | [-1.91, 1.20] |
| aligned | 199 | 63 | 287 | 32.09 | 11.34 | [9.14, 13.52] |
| predict | 194 | 66 | 323 | 33.87 | 9.56 | [7.24, 11.87] |
| more | 149 | 52 | 258 | 26.62 | 16.81 | [14.36, 19.24] |
| together | 154 | 41 | 244 | 25.67 | 17.76 | [15.37, 20.12] |
| pages | 251 | 65 | 178 | 29.66 | 13.76 | [11.47, 16.06] |

Erasing the question while retaining its position left 19, 19, 15 correct, respectively, for shared. The paired differences against Pages were -3.21 [-7.23, 0.60], 8.37 [5.39, 11.35], 36.14 [31.43, 40.95] percentage points. A gain on one language or writing system can conceal a loss on another in the average.

## Time to return the selected glyphs

Each reader saw 48 questions in each of three alternating passes on each device. The median gives milliseconds per question. Speedup divides the Pages total by the row total on that device. Agreement counts the original reply reproduced in 288 timed calls across devices. These times start from visual streams with boundaries and exclude weight loading. An automatic page camera adds parameters and time.

| Reader | Weights | CPU ms | CPU speedup | GPU ms | GPU speedup | Agreement /288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | 16,377,335 | 523.53 | 1.06 | 18.88 | 1.04 | 288 |
| shared | 16,377,335 | 519.87 | 1.06 | 18.32 | 1.07 | 288 |
| shifted | 16,377,335 | 521.34 | 1.07 | 19.01 | 1.05 | 288 |
| text | 16,377,335 | 528.25 | 1.07 | 18.80 | 1.06 | 288 |
| more | 381,666 | 7.41 | 71.38 | 4.84 | 3.88 | 288 |
| pages | 40,566,178 | 555.03 | 1.00 | 19.40 | 1.00 | 288 |


The reader had 40% as many weights as Pages and took 95% of its total CPU time and 93% of its GPU time, to the nearest percentage point. It ran the full glyph encoder, including on familiar print. These numbers describe the whole interval selector on supplied pictures. The most compact earlier reader (More) was much faster. Its mean accuracy was 16.81 points lower than Shared. These comparisons do not establish a hundredfold reduction in time or comparable quality on every collection.

## When the passage changes appearance

On the same 606 Chinese questions, an alternative printing of the passage left 368 correct for Shared and 104 for Pages. Earlier training material includes Wikipedia. The [overlap analysis](../page-encoder/glance/parallel/README.md) left 144 questions on 40 development articles that lacked a detected overlap across their admitted passages. These are a subset of the same 606. We checked both printings and kept all questions on each article in the same bootstrap draw.

| Printing | Shared /144 | Pages /144 | Gains | Losses | Difference in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| Original | 102 | 44 | 64 | 6 | 40.28 [31.43, 49.23] |
| Alternative | 92 | 32 | 66 | 6 | 41.67 [33.80, 49.64] |

The overlap test cannot exclude paraphrases. The DRCD test set was excluded. All questions in this report have been used in earlier research. The inference code uses the student's weights and the observed pictures. Teacher supervision enters during training.

## Checks

[The archive](freeze.json) binds 27,008 emitted spans. A second calculation recovered all the physical intervals, 862,512,348 legal interval scores and their winning addresses. No winning score tied. A separate recount checked 221 paired comparisons across 17 overlapping views and both timing ledgers against the recorded trials. Every timed output returned the same original interval. The full private answer archive is retained locally.
