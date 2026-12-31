# Is the next shape a useful clue?

[Protocol](protocol.md) · [Inference and proof](search.md) · [Question results](result.json) · [Strip results](lines.json) · [Independent checks](check.json)

Reading pairs in their observed order recovered 13 more exact answers among 512 requests on the two difficult Chinese styles. The same net gain held when the questions were also images. Looking backward through the pairs left the typed score unchanged. The direction of the visual sequence mattered. On these pages even the better decoder missed more than four questions out of five.

## An optional step after the camera

The Hands model locates a sequence of marks. This experiment keeps every mark and its bounding box. It can change only the interpretation of a known camera address, before any question is answered. The [implementation](../../../equisymbol/reading_chain.py) measures evidence for adjacency on the first 65,536 Chinese training lines, with no word list. There are 1,141,826 usable directed pairs with 153,781 distinct keys. Of these, 70,870 occur once. The resulting graph uses 988,236 bytes in arrays and 569,302 on disk.

The decoder balances the score lost by changing the camera’s row and column against the association between neighbouring signs. It maximizes the sum over the entire block of available glyphs. The [bound on discarding candidates](search.md) retains ties. It follows by considering the two incident edges that could possibly repay the optical cost. The integer objective distinguishes the direction of the edge. Local keeps the camera, Forward rewards a learned pair in reading order, and Backward rewards it in reverse. Backward keeps the same signs and costs while testing whether order matters.

## Questions after reading

Every row uses 128 previously evaluated passages in two fonts with two questions per picture. The primary comparison concerns Chinese passages printed in UKai and Long Cang with typed questions. The pictured condition also renders the questions. Displaced uses the same typed questions with the earlier mismatched pages. The English and Chinese controls use two earlier renderings per passage. These are digital fonts. A session contains both questions, with the same order for every decoder.

| Pictures | Exact out of 512, Local / Backward / Forward | Forward minus Local (points) | Fewer edits per 100 page signs |
|---|---:|---:|---:|
| Chinese styles | 73 / 73 / 86 | 2.54 [1.17, 3.91] | 3.56 [3.33, 3.81] |
| Both inputs pictured | 72 / 70 / 85 | 2.54 [0.98, 4.10] | 3.56 [3.33, 3.81] |
| Page exchanged | 1 / 1 / 2 | 0.20 [0.00, 0.59] | 3.56 [3.33, 3.80] |
| English | 327 / 327 / 327 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Chinese | 174 / 174 / 175 | 0.20 [0.00, 0.59] | 0.05 [0.02, 0.08] |

All 7,680 answer attempts count. Unavailable answers receive zero credit. Intervals are paired 95% passage bootstrap intervals. On the primary comparison, Forward relative to Backward gains 2.54 [1.17, 3.91] percentage points in exact answers and saves 2.93 [2.72, 3.15] edits per 100 signs.

The primary error rate fell from 23.59 to 20.03 edits per 100 page signs. Reversing the pairs brought it only to 22.96. Keeping Forward and changing just the page cut the number of exact answers from 86 to 2. The intact advantage was 16.41 points [12.70, 20.31]. All answers were delivered. The earlier English layouts gained nothing and the earlier Chinese layouts gained one exact answer.

## What happens when the writing is shuffled?

Each group has 384 images of 24 signs from a separate earlier camera diagnostic. The columns count edits across the 9,216 signs in each group. The last column compares the number of lines improved or harmed by Forward against Local.

| Input | Local | Backward | Forward | Better / worse lines |
|---|---:|---:|---:|
| passage | 402 | 394 | 321 | 63 / 2 |
| shuffled | 1005 | 1007 | 1009 | 0 / 4 |

Of 384 intact lines, 63 improved and two got worse. On shuffled lines none improved and four got worse. The pair score can favor a familiar combination at the expense of an unusual name or sequence. Preserve the source crops. These results qualify Forward for an optional application test. They leave the default reader unchanged.

Reading 1,792 pictures for all conditions took 199.19 seconds including 165.45 for the camera scan and 14.48 for the pair search in both directions. Answering and saving the entire experiment including those reads took 971.29 seconds. A [correction to the checker](../../../tests/test_reading_chain_archive.py) distinguishes a line delimiter from an immutable visual address. The first check stopped before grading. No picture was read again to produce the answers. All 2,048 comparable Local answers matched the earlier CPU archive.

These results use one CPU core. The [fit](fit.json), [inference](read.json), [complete response check](seal.json) and [recount](check.json) retain the execution details. A single optical pass supplies the three readings. This experiment measures an effect on the same material as the earlier camera study. A claim of transfer would need new pages.
