# Finding the subject of an illustrated question

In 512 Chinese questions about character history, a reader trained to find a name inserted into a sentence chose the right entry 420 times. The same picture writer then gave 373 replies with the requested character, reading and two original illustrations in the correct order. Earlier training on pairs of questions gave 336 such replies. When a question named two candidates, the new reader often lost track of the second one.

## What changed

We continued the [paired reader](../) on 1,048,576 insertions into Chinese instruction and dialogue data from seven collections. Each insertion had a control with the same subject, position and surrounding characters in scrambled order. We trained a separate copy on that control. Both 329,522-parameter readers also rehearsed the earlier supervised tasks. Each took 21,856 updates on one RTX 4090 D, about 258 seconds and 3.91 GB peak allocated memory. Generation used the same library and writer in all four conditions. The writer had previously seen some of these character families. No Qwen answerer ran in this comparison.

The insertions cover 108,434 distinct subjects. We withheld the 256 evaluation families as subjects. The surrounding language can still contain these characters. These are constructed requests and the insertion objective often puts a name in an unlikely place.

## Can it find both original pictures?

The [selection](selection.json) crosses 32 new authored Chinese wordings with 256 previously studied characters, two wordings per character. Each question was asked again with the two requested stages exchanged. The picture check requires the two exact source images in order, correct name and tone, a valid completed answer and no malformed picture mark. It does not grade the historical explanation. In the final column the first answer must also pass the source citation check.

| Reader | Correct title | Illustrated | Stages exchanged | Both orders | Also cited |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spelling | 205 | 189 | 188 | 178 | 168 |
| Paired reader | 376 | 336 | 341 | 320 | 300 |
| Scrambled context | 405 | 366 | 367 | 351 | 327 |
| Original context | 420 | 373 | 375 | 356 | 334 |

Each column counts questions out of 512. Relative to the paired reader, the illustrated gain was 7.23 percentage points. Paired 95% intervals were 4.30 to 10.16 points resampling characters and 1.17 to 14.06 resampling wordings. Relative to the scrambled control, the gain in **title selection** was 2.93 points. The intervals were 0.59 to 5.27 and −1.95 to 8.20 points respectively. The evidence for a specific benefit from word order remains inconclusive.

## Why the earlier readers remain available

On the 5,234 earlier requests, the new reader improved Chinese title selection for illustrated answers from 170 to 209 out of 256. English questions about word origins fell from 119 to 112 out of 128. Correct retrieval in both languages fell from 118 to 112. Both losses exceeded the [permitted three points](plan.md). In questions that asked for the later of two candidates, correct selections fell from 104 to 83 out of 128. On Chinese four-way replacement contrasts the count fell from 110 to 82. These are repeated selection tests. No new prose was generated for them. We have kept the previous default.

## Evidence

* [Protocol](plan.md), [training specification](training.md), [source counts](training.json) and [input replay](input-replay.json).
* [Scrambled fit](shuffled.json), [intact fit](intact.json), [generation](freeze.json), [measurements](measurements.json) and [paired results](result.json).
* The [independent check](verification.json) covered 366,215 input cells, 18,774 ranges, 4,608 picture returns, 664 totals and 72 intervals. There were 4,096 logical replies and 1,767 distinct writer calls. Identical inputs reuse the same emission. The first [scoring pass](../../../../../research/score_stream_insertion.py) tried to compare three writer fields on the repeated selection-only tasks. It now verifies the scope and equality of every shared field. The [second implementation](../../../../../research/verify_stream_insertions.py) reproduced the decisions from the original records. Predictions did not change.
