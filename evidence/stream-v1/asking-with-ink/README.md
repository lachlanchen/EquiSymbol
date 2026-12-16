# A learned visual query finds more of the right articles

[Question and protocol](protocol.md) · [Visual reader](../glyph-context/) · [Writer](../page-encoder/writing/glyph-law/student/) · [Earlier dedicated reader](../page-encoder/writing/library/)

A single 128-dimensional query raised complete illustrated answers from 83 to 216 out of 1,024 when the compact writer had to find its own article. The same writer completed 477 requests with the relevant page supplied. Only 19 of the new successes were in Chinese. The query failed both the title selection requirement and the minimum of one third of the illustrated requests. We retain the earlier reader.

## Finding the subject of a question

We rendered the input as a stream of pictures and reused the Shared reader's visual projection, recurrent layers, attention and learned interval scorer. A trainable vector occupied its single question slot. This lets the network return an exact interval from a request without a word list or title annotations at inference. All other weights stayed fixed. A zero vector tested the same operation without learning a query.

We trained on 2,651,441 book requests from 253,838 families, 120,801,573 marks in all. One pass took 10,364 optimizer updates. The [fit](fit.json) took 143.82 s on one RTX 4090 D with 4.15 GiB peak allocated and 39.31 kJ on the board. A frozen input table of 28,333 optically measured forms accelerated training. Each observed picture remains available for the return interval.

| Development requests | Number | Zero | Learned | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 102,634 | 17,241 | 38,650 | 25,233 | 3,824 |
| One mark | 13,114 | 2,871 | 5,049 | 2,871 | 693 |
| Longer title | 89,520 | 14,370 | 33,601 | 22,362 | 3,131 |
| One input field | 99,592 | 16,716 | 37,922 | 24,858 | 3,652 |
| Two input fields | 3,042 | 525 | 728 | 375 | 172 |

The [sealed intervals](intervals.json) give [37.66% exact](titles.json), up 20.86 percentage points. Any original annotated occurrence was acceptable. We kept both input fields in their original order without indicating the boundary to the reader. The 80% target was missed.

## Returning the page and writing from it

The 256 families in this repeated diagnostic each supply two languages and two orders for historical illustrations. The writer had to use the correct article, name the subject, include a matching pronunciation with tone marks, return the two original images in the requested order and terminate naturally. Complete answers can contain other errors. We did not grade the full historical argument. These questions and some families have been seen in earlier experiments. An illustrated response can reuse drawings from a retrieved page.

| Reader and writer | Correct page /1,024 | English /512 | Chinese /512 | Complete /1,024 | All four /256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guided, autonomous | 94 | 83 | 0 | 83 | 0 |
| Learned query, Guided | 375 | 197 | 19 | 216 | 5 |
| Correct article supplied, Guided | 1,024 | 281 | 196 | 477 | 62 |
| Dedicated pointer, larger writer | 934 | 334 | 214 | 548 | 95 |

The new query opened 549 pages, including 174 wrong articles. The other 475 selections had no matching entry. No request received a second try. The writer returned new pixels and stopped on all 549 visits. Of its 216 complete answers, 211 included a supporting citation under the original rule. The larger system also used a different writer and training history. Its score compares complete systems.

Against autonomous Guided the new system gained 116 and lost two in English, a difference of +22.27 points [17.58, 27.15]. In Chinese it gained 19 with no losses, +3.71 [1.76, 5.86]. The overall gain was 12.99 points [10.35, 15.82]. The paired 95% intervals resample whole families 10,000 times. All 1,024 observations enter each overall result.

## Full cost and checks

The reader, pen, original line camera and query together have 20,732,361 learned values. The new 680-byte tensor file includes a binding to the trained reader. The search also requires a 212,910,080-byte local index and 110,539,648 bytes of pictures. The first launch stopped at the index path before issuing a single visit. We corrected the path type and preserved that log. The completed [visual release](illustrations.json) took 73.53 s before grading. The 1,024 individual visits took 26.57 s (median 28.82 ms). Batched writing including reconstruction and recording took 26.31 s.

The [optical readings](reading.json) precede the [scored comparison](result.json). A [separate recount](../../../research/asking_with_ink/recount.py) checked development addresses by endpoint pair, all four conditions and all nine intervals against the original records. The book questions, index, pictures and raw answers remain private.
