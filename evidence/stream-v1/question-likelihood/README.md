# When a question helps find its own page

Of 320 pages, the reader found **168 twice**, once for each question. It previously found 122 twice using the adjusted image ranking alone. Requiring the correct page and **both complete answers** gave 88 successful pairs, up from 70. Chinese accounted for 11 of the extra pages found and none of the additional complete pairs. On that collection the reader kept only nine of the 32 successes possible with the right page supplied. The [registered comparison](protocol.md) required at least half in each collection. We kept the earlier application.

The [previous copy score](../glyph-concordance/) rewarded a run if it was rare on the pages. A common instruction can be rare there yet highly predictable in questions. Our [estimator](../../../equisymbol/visual_dialogue/question_likelihood.py) learns a probability for the next pictured mark from up to four of its predecessors on training questions. It compares writing a question from this background alone with having the additional option of copying a run of up to eight marks from a candidate page. Every allocation of those two operations contributes. The [proof](theory.md) gives the recurrence for the likelihood ratio and explains the use of image rank.

## Search

| Collection | Pages | Adjusted images | One mark | No history | No image rank | Complete score |
|---|---:|---:|---:|---:|---:|---:|
| English | 128 | 42 | 38 | 30 | 67 | 71 |
| Chinese | 128 | 34 | 25 | 50 | 39 | 45 |
| Dictionary entries | 64 | 46 | 51 | 36 | 48 | 52 |
| Total | 320 | 122 | 114 | 116 | 154 | 168 |

Each count requires both questions to find their original page. The one-mark control limits copy length. The no-history control retains only a unigram background. The last two columns use the same likelihood ratio. The complete score also divides by squared image rank. As both terms depend on the question, we use this quantity for ranking.

Against adjusted images, the complete score gained 59 pairs and lost 13, an increase of 14.38 percentage points (paired 95% interval 9.38 to 19.38). The change against no history was 16.25 points (11.25 to 21.25), and against no image rank it was 4.38 points (0.94 to 7.81). Chinese did better with no history. A follow-up would need a prospective test before changing the score by language.

## Reading and answering

| Collection | Earlier | New | Gains | Losses | Keep earlier answers on identical inputs | Right page supplied |
|---|---:|---:|---:|---:|---:|---:|
| English | 28 | 42 | 15 | 1 | 43 | 68 |
| Chinese | 9 | 9 | 2 | 2 | 9 | 32 |
| Dictionary entries | 33 | 37 | 8 | 4 | 37 | 45 |
| Total | 70 | 88 | 25 | 7 | 89 | 145 |

With the same fitted writer, the joint gain was 5.63 points (2.19 to 9.06). The difference was 10.94 points in English (5.47 to 17.19), zero in Chinese (−3.13 to 3.13) and 6.25 on the entries (−4.69 to 17.19). Among 401 requests whose page and question images were unchanged, seven reply packets differed. Holding those inputs' earlier answers fixed increased the total by one.

The collections and questions were used before. We computed 10,000 paired bootstrap draws over whole source pages within each collection. Intervals measure variation across these reused pages. The [independent calculation](recount.json) checked all 2,560 score vectors, the 640 selected paths, the 32 intervals and the release decision. The images, per-question records and counts derived from private materials stay on the workstation. [Selected pages and replies](sealed.json) and [scores](result.json) bind their digests.

## Work on one RTX 4090 D and one CPU core

The [new fit](fit.json) used 1,342,908 marks of 3,923 shapes in 11,264 training questions. It took 12.18 seconds including 7.12 for rendering. The saved table occupies 1,372,454 bytes. After loading, building the three volumes took 0.035 seconds. The [complete score](rank.json) used 6.95 seconds for 640 questions on the saved copies and image ranks. The full ranking study including controls took 24.20 seconds. [Generating all replies again](write.json) required 219.49 seconds including setup, 45.35 kJ over the board-counter interval and 17.58 GiB peak allocated GPU memory.

These are incremental costs. The [image experiment](../page-search/) spent 457.5 seconds encoding and 440.1 seconds fitting the projection. Packed search took 1.92 seconds for 640 queries after preparation. [Adjustment](../page-centering/) took 91.85 seconds to fit. [Copying](../glyph-concordance/) all pages and questions cost another 575.3 seconds and 133.75 kJ. The raw image index uses 896,360 bytes for 112,045 codes alongside the projection, offsets, pictures and private copies. The writer retains the shared 8B backbone. A small table for scoring the questions does not remove these costs.
