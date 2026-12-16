# Locating and reading words in original scans

[Data boundary](protocol.md) · [Detector](locate.json) · [Reader](read.json) · [Optical scores](alignment.json) · [Recount](optical-check.json)

The model located and read **76,032 of 95,678 words** on 519 pages from 256 documents excluded from fitting. The pages are from the training split of DocVQA. The reference boxes and words come from its [separate OCR archive](geometry.md). Agreement with this archive can reproduce an OCR error. The [validation study](validation.md) tests answers to the human questions separately.

## How the input becomes a stream

A 16,205-parameter network proposes word rectangles on a reduced image. The reader samples each proposed word from the original scan. A 671,813-parameter network maps the ink to a sequence of pictured directions. Consecutive frames can support a single mark. The raw boxes and frame positions survive both uncertain and confident readings. No external OCR or user crop enters this procedure.

With **supplied rectangles**, 95,271 words contain 1–32 printable nonspace marks. Changing the camera weights on the same inputs raised exact matches from 20,117 (21.12%) to 87,118 (91.44%). Edits per target character fell from 61.14% to 3.69%. Supplied geometry isolates transcription. These counts exclude the other 407 boxes.

With **automatic rectangles**, the detector proposed 102,671 words. We matched these proposals to all positive-area annotations in order of decreasing confidence, breaking ties by original order. Each requires at least half intersection over union with an unused reference.

| Test | Matches | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Location | 86,383 | 84.14% | 90.29% | 87.10% |
| Location and exact word | 76,032 | 74.05% | 79.47% | 76.66% |
| Location and word ignoring case | 76,553 | 74.56% | 80.01% | 77.19% |

There were 115,379 character edits against 492,438 annotated characters (23.43%), counting a missed word as deletions and a spurious word as insertions. This measure does not check the order of lines.

## What the reader can find on these scans

A separate [calculation](../../../research/document_reading/optical_check.py) uses integer intersections, cross-products to choose the best unclaimed box and an independent edit-distance recurrence. It reproduced the location, spelling and edit counts. It also found that replacing a transcript with the measured stream both removes and introduces literal matches.

| Form of match | Source OCR | Automatic stream | Lost | New |
| --- | ---: | ---: | ---: | ---: |
| Verbatim | 1,609 | 1,464 | 231 | 86 |
| Lowercase | 1,769 | 1,585 | 267 | 83 |
| Lowercase without spaces | 1,919 | 1,672 | 284 | 37 |

The denominator is 2,097 diagnostic questions. We joined words in reading order with a single space, retaining a marker for an unassigned word. A match could point to the wrong field. An absent string might reflect formatting or OCR errors. Neither is a measure of question answering.

For [selector training](selector.md), we kept 37,366 questions from the remaining 9,675 pages. In the [supervision archive](supervision.json), 36,600 automatic readings and 36,812 supplied readings admitted a weak interval target. These cover 37,120 distinct questions. The 246 with no qualifying target stay in the record. The two conditions cover 137,542 overlapping windows, or 101,663,428 input positions counting repeated appearances. Validation questions and all 256 diagnostic documents remain outside the fits.

## Cost on one RTX 4090 D

[Detector training](locate.json) used 41,280 updates, 213.13 s and 44.27 kJ at the board. [Recognition training](read.json) used 26,896 updates, 226.16 s and 61.68 kJ. Peak live tensors took 11.78 and 7.87 GiB respectively. Each fit used the same single RTX 4090 D in turn. These costs include the timing trial in the service wall time. Board energy covers the recorded training interval.

Reading all 10,194 original scans took 139.63 seconds inside the synchronized visual call (13.70 ms/page). The full job took 456.04 seconds including source loading, verification, extra supplied-box runs, output storage and scoring. Neither number is a question-answering latency.
