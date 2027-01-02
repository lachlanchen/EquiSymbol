# Find a word or a drawing on the same page

[Design](protocol.md) · [Training images](training-images.md) · [Methods](../../../research/reading_marks/) · [Input and output](../../../equisymbol/reading_marks/) · [Results](grade.json) · [Recount](check.json)

Mixed found 427 of 676 drawings, compared with 36 for Words. The gain came with a loss of 35 word answers. In the strictest test the reader had to answer each question correctly when its answer was printed as a word and again when its answer was drawn. Mixed solved 28 of 338 such cases, compared with three for Words and 39 for Change.

## Keep the page intact

The small bidirectional reader selects a contiguous interval up to 96 positions long. Each recognized mark supplies a visual vocabulary key. For an unfamiliar mark the reader sees 384 measurements of a 32-pixel square view. Repeated pixels can match across question and page without a character code. The answer packet keeps both the original crops and the proposed reading in order. A marker in the human-readable transcription is only a placeholder. It cannot reproduce an unfamiliar drawing.

Prior is the [original reader](../open-reading/). Words and Mixed start from precisely those weights. We continued training all 21,739,748 floating parameters. Both fits used the same three permutations of 3,156 complete question pairs (1,420 English and 1,736 Chinese), 789 updates per fit. Their 3,145,728 discrete code assignments remained fixed. Words saw the original passage. Mixed saw one answer replaced by a drawing with the other left as words. Across the two fits the question order and selected source occurrences agree.

We began with 1,156, 1,173, 1,143 pages containing zero, one or two distractor drawings respectively. Requiring both complete training views to fit left 1,055, 1,062, 1,039 pages in these groups. [The previous comparison](../mixed-intervals/) used the same source pool. Change routes a question to one of two answer mechanisms. Interval scores word spans and drawings jointly at the end of the 4B reader.

Training took 37.6 and 38.2 seconds for Words and Mixed respectively. We excluded 316 English training pairs because one of the views exceeded 960 glyphs with the question. Every Chinese training pair fit. One vocabulary and the same architecture served both types of answer.

## What both questions required

Each case gives two prints of a paragraph. The first answer appears as a drawing in one and as words in the other. Each of the two questions is submitted separately on both. The 338 cases come from 307 groups of linked articles. These previously examined MLQA questions, constructed layouts and inserted drawings measure transfer within the experiment. They do not establish generalization to new books or arbitrary photographs. All methods use the same [recorded optical layer](../mixed-quotes/read.json).

| Set | Cases | Method | Words | Drawings | Individual | Both | Four | Literal words | Literal four |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 338 | Prior | 182 | 31 | 213 | 17 | 2 | 159 | 0 |
| All | 338 | Words | 185 | 36 | 221 | 15 | 3 | 161 | 0 |
| All | 338 | Mixed | 150 | 427 | 577 | 111 | 28 | 133 | 21 |
| All | 338 | Change | 237 | 545 | 782 | 195 | 39 | 203 | 27 |
| All | 338 | Interval | 213 | 540 | 753 | 184 | 37 | 184 | 27 |
| German | 64 | Prior | 9 | 1 | 10 | 1 | 0 | 8 | 0 |
| German | 64 | Words | 8 | 1 | 9 | 0 | 0 | 6 | 0 |
| German | 64 | Mixed | 4 | 69 | 73 | 2 | 0 | 4 | 0 |
| German | 64 | Change | 36 | 95 | 131 | 27 | 3 | 31 | 1 |
| German | 64 | Interval | 38 | 94 | 132 | 31 | 6 | 31 | 4 |
| English | 128 | Prior | 116 | 23 | 139 | 16 | 2 | 98 | 0 |
| English | 128 | Words | 112 | 25 | 137 | 14 | 3 | 95 | 0 |
| English | 128 | Mixed | 102 | 162 | 264 | 81 | 25 | 89 | 18 |
| English | 128 | Change | 123 | 218 | 341 | 104 | 28 | 102 | 18 |
| English | 128 | Interval | 114 | 227 | 341 | 104 | 25 | 97 | 17 |
| Spanish | 64 | Prior | 19 | 3 | 22 | 0 | 0 | 18 | 0 |
| Spanish | 64 | Words | 20 | 5 | 25 | 0 | 0 | 19 | 0 |
| Spanish | 64 | Mixed | 9 | 84 | 93 | 6 | 0 | 8 | 0 |
| Spanish | 64 | Change | 24 | 100 | 124 | 19 | 1 | 21 | 1 |
| Spanish | 64 | Interval | 32 | 95 | 127 | 25 | 3 | 30 | 3 |
| Chinese | 82 | Prior | 38 | 4 | 42 | 0 | 0 | 35 | 0 |
| Chinese | 82 | Words | 45 | 5 | 50 | 1 | 0 | 41 | 0 |
| Chinese | 82 | Mixed | 35 | 112 | 147 | 22 | 3 | 32 | 3 |
| Chinese | 82 | Change | 54 | 132 | 186 | 45 | 7 | 49 | 7 |
| Chinese | 82 | Interval | 29 | 124 | 153 | 24 | 3 | 26 | 3 |

Each case contributes two possible word hits, two drawing hits, four individual answers, two possible pages with both answers right, and one four-answer result. A drawing must have the exact location and both original and interpreted marks. Words require the annotated spelling after NFKC normalization and whitespace removal. Literal scores keep the spelling unchanged. A failure to read or to fit the request earns zero.

A [length check after scoring](../../../research/reading_marks/length.py) found 85 word and 85 drawing requests over the limit. Supplying every missing word answer correctly could raise 150 to at most 235 out of 676, short of the planned 338. Even all 85 missed drawings could only bring the score to 512, the minimum allowed by the five-point retention condition. On the 289 cases where all four requests fit, Mixed solved 28 and Change solved 35.

## Paired differences

Each line subtracts the indicated comparison from Mixed. Gains and losses count cases with a positive or negative difference on that measure. Changes and 95% percentile limits are in percentage points. We resampled all questions and printings in each linked group together 10,000 times (PCG64, seed 30270634).

| Against | Measure | Gains | Losses | Change | Low | High |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Change | Four answers | 13 | 24 | -3.25 | -6.80 | 0.29 |
| Change | Words | 33 | 109 | -12.87 | -16.42 | -9.33 |
| Change | Pictures | 42 | 124 | -17.46 | -21.96 | -12.99 |
| Change | Both on a page | 26 | 102 | -12.43 | -15.79 | -9.01 |
| Change | Individual | 48 | 166 | -15.16 | -18.21 | -12.16 |
| Prior | Four answers | 26 | 0 | 7.69 | 5.01 | 10.68 |
| Prior | Words | 10 | 41 | -4.73 | -6.98 | -2.53 |
| Prior | Pictures | 261 | 0 | 58.58 | 54.64 | 62.61 |
| Prior | Both on a page | 75 | 3 | 13.91 | 10.79 | 17.30 |
| Prior | Individual | 243 | 4 | 26.92 | 24.70 | 29.20 |
| Interval | Four answers | 13 | 22 | -2.66 | -6.07 | 0.87 |
| Interval | Words | 45 | 95 | -9.32 | -13.18 | -5.41 |
| Interval | Pictures | 43 | 122 | -16.72 | -21.47 | -11.93 |
| Interval | Both on a page | 30 | 93 | -10.80 | -14.43 | -7.19 |
| Interval | Individual | 62 | 154 | -13.02 | -16.52 | -9.58 |
| Words | Four answers | 25 | 0 | 7.40 | 4.78 | 10.32 |
| Words | Words | 10 | 45 | -5.18 | -7.25 | -3.13 |
| Words | Pictures | 258 | 0 | 57.84 | 53.83 | 61.90 |
| Words | Both on a page | 74 | 1 | 14.20 | 11.09 | 17.54 |
| Words | Individual | 242 | 4 | 26.33 | 24.19 | 28.53 |

Replacing answers with drawings raised the fraction of complete cases by 7.40 percentage points relative to Words (95% interval 4.78 to 10.32). Across the individual questions, the drawing gain was 57.84 points (53.83 to 61.85), and the word loss was 5.18 points (3.13 to 7.25). Against Change, Mixed gained 13 and lost 24 complete cases. The interval on the difference includes zero.

Mixed did not qualify for the application. It missed the word count, the drawing retention requirement and the comparison with Change. Only English and Chinese training pairs were available. On the 128 German and Spanish cases Mixed solved none completely. A longer input could cover more pages but it cannot account for this failure on short questions.

## What was checked

| Model | Verified | Too long | Unavailable | Returned glyphs | Restore s | Requests s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 1182 | 170 | 0 | 8445 | 0.159 | 7.541 |
| Prior | 1182 | 170 | 0 | 23401 | 0.323 | 9.634 |
| Words | 1182 | 170 | 0 | 20942 | 0.157 | 8.948 |

All requests include decoding the saved glyph inputs into model features. Request time includes selecting and saving the reply. The shared camera ran earlier and its cost is excluded. The [replay](reopen.json) checked each returned crop on both planes. A second implementation recomputed 6,760 decisions and 20 paired intervals. All counts and interval endpoints agreed.

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board Wh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [course](course.json) | 52.83 | 52.11 | 1.68 | — | — |
| [words](words.json) | 44.33 | 43.58 | 2.20 | 3.05 | 3.08 |
| [mixed](mixed.json) | 44.04 | 43.24 | 2.24 | 2.97 | 3.03 |
| [emit](emit.json) | 56.36 | 55.53 | 1.99 | 0.27 | 1.39 |
| [reopen](reopen.json) | 30.37 | 30.29 | 1.20 | — | — |
| [grade](grade.json) | 1.09 | 1.07 | 1.30 | — | — |
| [check](check.json) | 0.63 | 0.62 | 0.71 | — | — |

One CPU core, no swap and one RTX 4090 D for the GPU stages. Host memory is the process group peak. GPU memory is peak allocation. Energy covers the whole board, including other activity on that device.
