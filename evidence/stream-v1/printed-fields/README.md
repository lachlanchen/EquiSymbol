# Finding the right date on a crowded page

A useful dictionary answer should show the reader which entry it came from. Two words on the same page can carry different dates. On 64 such pages of John Ayto’s dictionary our 2.36M-parameter reader **found both headings and returned both date labels on 61 pages**. A large visual writer given the correct page answered both questions correctly on 35. With the small reader's simplest matching rule the count reached 64. These are readings of printed date codes such as OE, not independent estimates of when English words originated.

The two methods have different information. The small reader learns from other entries in this edition and searches the whole book. The 8B Ink writer sees only the given page and question, with no new training on these headings. Neither receives a document text layer. The comparison addresses a practical choice between readers. It does not measure reading skill at matched training data, or the energy required to reach an equal level of quality.

## What reached the right place?

Each of 128 questions names a different word. A **located answer** must give the correct two characters, find the correct page, and place the centres of the two predicted boxes inside the corresponding heading and label. A pair gets credit only if both questions succeed. Type and camera here refer to two renders of the question. The dictionary page stays the same.

| Question and method | Correct label /128 | Located /128 | Both labels /64 | Both located /64 |
|---|---:|---:|---:|---:|
| Type, distribution agreement | 125 | 125 | 61 | 61 |
| Type, single paths | 128 | 128 | 64 | 64 |
| Type, 8B given page | 89 | — | 35 | — |
| Changed print, distribution agreement | 125 | 124 | 61 | 60 |
| Changed print, single paths | 126 | 126 | 62 | 62 |
| Changed print, 8B given page | 111 | — | 49 | — |

Against the 8B writer the primary pair difference was +40.6 percentage points (95% page bootstrap interval +26.6 to +54.7) for ordinary type and +18.8 (+6.3 to +31.3) after changing the type and applying camera perturbations. The first comparison has 28 gains and two losses. Exchanging the two issued answers on each page left no correct pairs for either reader in either print. Since the codes differ by construction, a constant answer cannot get a pair right. In the changed print one correct primary code came from a wrong page. Three primary requests per print returned a heading without a linked label.

## Finding an entry from just the word

Each cell below gives the number of questions with the right page and, after the slash in the last two rows, the number with the heading centre inside the correct box. All methods know the volume. The first four use earlier page search. Their evaluation stops at the page. The combined typed control can use the original string even for the changed picture.

| Reader | Ayto /128 | Jin roots /80 | Jin affixes /80 | Changed Ayto /128 | Changed roots /80 | Changed affixes /80 |
|---|---:|---:|---:|---:|---:|---:|
| [Optical runs](../reading-paths/) | 73 | 62 | 43 | 55 | 53 | 36 |
| 2B, picture | 79 | 44 | 49 | 68 | 54 | 54 |
| Optical + 2B, picture | 98 | 63 | 63 | 90 | 68 | 58 |
| Optical + 2B, typed | 111 | 70 | 60 | 100 | 73 | 56 |
| Distribution agreement | 128 / 127 | 78 / 78 | 70 / 66 | 128 / 125 | 77 / 77 | 66 / 63 |
| Single paths | 128 / 128 | 79 / 79 | 80 / 79 | 128 / 128 | 79 / 79 | 79 / 78 |

The primary page gains over optical runs in ordinary print were +43.0 points in Ayto (+33.6 to +52.3), +20.0 in Jin roots (+11.3 to +30.0), and +33.8 in Jin affixes (+21.3 to +46.3). We resampled whole pages 10,000 times for each interval. Intervals are individual, with no correction for multiple comparisons.

**Where the gain stops.** The simpler rule matched or beat agreement on all six heading totals. In the affix book agreement lost 14 headings and gained one in normal print, a difference of −16.3 points (−25.0 to −7.5). Agreement scored three fewer ordinary date pairs (−10.9 to 0 points). The evidence supports the learned detector, word reading and linked field as a system. It gives no reason to attribute the gain to summing over possible spellings. The [mathematical result](matching.md) establishes how to compute this sum. It says nothing about the quality of its ranking.

## What was fitted and delivered?

The [registration](protocol.md), [source checks](inspect.md) and [method](method.md) precede this comparison. After excluding the selected words, 4,510 heading examples on 681 other pages taught the marks and layout. They included 1,562 linked codes. A further 57,344 printed lessons gave practice finding the requested letters. These include instructions in 37 frames. The two evaluation frames and the 288 selected terms were outside the training labels. Words may occur in training prose. The books are familiar and the headings deliberately restricted to 5–16 lowercase ASCII letters with clear editorial addresses. Some book labels have assisted geometry. The changed print is a controlled perturbation. Generalization to other books, uncurated physical photographs and arbitrary dialogue is open.

The [fit](fit.json) took 11,800 updates and 263.7 seconds on one RTX 4090 D, with 2.16 GB of peak allocated device memory and 37.75 kJ measured on the board. Its weights occupy 9,518,892 bytes. A separate [indexing process](directory.json) took 174.5 seconds. It recorded distributions for 35,926 detections on 1,895 pages in 32,388,859 bytes in addition to the original books. These costs exclude book preparation and system dependencies.

The [CPU app](../../../equisymbol/document_eye/field_station.py) issued all 832 primary replies again. It verified the cited page and reproduced the original PNG and EQG bytes, including 1,082 copied crops without a token assignment. A crop here is a whole heading or label. The [delivery check](delivery.json) also compared token IDs, a glyph stream, a transmitted stream and a picture on the first standard request for each task and book. Opening the local collection took 4.75 seconds. Once open, the median was 190 ms and the 95th percentile 298 ms on one CPU core through full-page delivery. Browser time and response quality are separate.

The [seal](seal.json) binds original outputs and controls before grading. The [recount](check.json) checks 4,992 physical decisions, 2,880 page comparisons, 256 writer answers and 94 intervals against the [results](result.json). The code for [data selection](../../../research/printed_fields/reserve.py), [training](../../../research/printed_fields/train.py), [generation](../../../research/printed_fields/native.py), [scoring](../../../research/printed_fields/grade.py) and [replay](../../../research/printed_fields/serve.py) uses the addressed local editions. Book text, pictures and individual requests stay private. All questions here have entries. A [separate test](../open-fields/protocol.md) asks when the model should decline a lookup.
