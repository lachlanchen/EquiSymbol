# Finding an answer on a full page

[Open the book reader](https://lachlan.lazying.art/EquiSymbol/book.html?lang=en&sample=leaf) · [Study plan](design.md) · [Offset calculation and proofs](offsets.md) · [Measurements](result.json)

A 381,666-parameter network trained on at most 960 glyphs can find answers much farther down an English page. On 1,190 pictured questions, **335** exact selections came from windows with aligned scores, compared with **287** after ordinary averaging, **108** from the first window and **265** from a single extended attention pass. The same adjustment produced 63 Chinese answers, equal to ordinary averaging. Both prespecified bilingual criteria failed.

## Put scores on a common scale

A window can add a constant to every candidate score without changing a single probability inside it. Comparing the highest unnormalized score from one window with another therefore depends on arbitrary offsets. The reader measures the difference on **the same candidate intervals** visible in two adjacent windows. Their mean difference estimates the relative offset. The reader adds those offsets along the chain, corrects each score and averages the available measurements at each address. The correction is exact for additive shifts. Changes to the relative ordering inside a window remain.

The question stays in every window. At least 192 passage cells overlap. The score band includes every answer of up to 96 cells, even when a natural break in the page falls inside a word. The selected address gives back the original pictures. The decoder needs no textual spelling to do so.

## What the reader found

All 1,190 paired questions in [XQuAD](https://github.com/google-deepmind/xquad) were evaluated in both languages. Each article consists of its available paragraphs in publisher order, separated by blank cells. The article title and the index of the paragraph containing the answer are withheld. A second run supplied that paragraph alone. These inputs reuse a development benchmark. The network is the original [Shift model](../glance/find-shift.json), with no further fitting. The wider field of view does not change the answer width. Thirteen English requests lacked an eligible short target and count as misses.

| View and scoring rule | English, in paragraph | English, exact | Chinese, in paragraph | Chinese, exact |
|---|---:|---:|---:|---:|
| First window | 392 | 108 | 848 | 53 |
| Best local log probability | 677 | 246 | 881 | 60 |
| Largest raw score | 724 | 264 | 838 | 51 |
| Mean at each address | 732 | 287 | 898 | 63 |
| Mean after alignment | 934 | 335 | 898 | 63 |
| Full attention | 995 | 265 | 996 | 65 |

Exact requires the complete selection at an accepted location in the indicated paragraph. A position elsewhere with identical ink can receive separate image credit. Counts in each row refer to the full article. When given only the indicated paragraph the aligned reader returned 388 English and 86 Chinese exact answers. Erasing the question while keeping its length reduced full-article accuracy to 15 and zero. Of the 834 English and 242 Chinese questions for which every eligible answer extended past the first window, the aligned reader answered 250 and 13 respectively. Across translations 27 of 1,190 question pairs were correct in both languages.

| Aligned minus control | English, percentage points | Chinese, percentage points |
|---|---:|---:|
| Mean | +4.03 [2.81, 5.44] | 0.00 [−0.25, 0.25] |
| Best local log probability | +7.48 [5.72, 9.39] | +0.25 [−0.67, 1.17] |
| First window | +19.08 [16.46, 21.64] | +0.84 [0.00, 1.70] |
| Full attention | +5.88 [3.85, 7.95] | −0.17 [−1.00, 0.63] |

The 95% intervals resample 48 articles together with their questions, with 10,000 paired draws. Against the ordinary mean, alignment gained 50 English answers and lost two. It gained and lost one Chinese answer. The lower limit against the first window was exactly zero in Chinese. The longer reader remains optional.

### Finding the paragraph and finding the answer

Full attention found the right paragraph more often in both languages. It lost to alignment on English exact answers. A subsequent [count of the original errors](recount.json) gives mutually exclusive outcomes, checking for an eligible target first.

| Aligned result | English | Chinese |
|---|---:|---:|
| Exact | 335 | 63 |
| One boundary correct | 148 | 159 |
| Other overlap | 35 | 192 |
| In the paragraph, no overlap with any accepted answer | 409 | 484 |
| Outside the paragraph | 250 | 292 |
| No eligible short target | 13 | 0 |

Two questions about the same paragraph give a stricter test. Pick the first pair whose sets of eligible answer locations are physically disjoint. On full articles the aligned model answered both on 29/236 English and 0/237 Chinese pairs. A change of location on hiding the question does not establish understanding.

## Cost and fidelity

| Method | One CPU core, ms | RTX 4090 D, ms |
|---|---:|---:|
| First window | 12.99 | 6.98 |
| Best local log probability | 56.14 | 10.55 |
| Largest raw score | 45.34 | 9.42 |
| Mean | 46.64 | 9.51 |
| Aligned | 46.36 | 10.64 |
| Full attention | 43.38 | 7.54 |

These are median sweep times divided by 32 requests, using the first long request per article up to 16 articles per language, one warm pass and three timed passes. The aligned run processed 117,065 cells for 80,649 supplied cells, including the repeated question. Although attention is local, repeating those cells and merging the scores cost more here than one global pass. The weights contain 1,526,664 bytes in single precision. A separate 80-byte protected address selects a strip. In a transport check with a specified address, an unnamed coloured glyph beyond position 1,024 survived errors in all four codewords, as many as 31 flipped bits per start digit and 63 in the length. This test supplies the address.

The [original run](freeze.json) scored 3,025,146,892 eligible intervals and returned 57,120 strips in 319.5 seconds. All 4,392 short requests with controls matched the original singleton selection. The [replay](audit.json) checked the stored score arrays and the output pictures. A [second implementation](../../../../research/recount_stream_scroll.py) reproduced all 1,218 intervals and checked 768 timed answers per device against the originals. The [CPU](cpu.json) and [GPU](cuda.json) ledgers include the measurements. Page contents and answer records stay local. The [browser edition](book/) uses a separate implementation.
