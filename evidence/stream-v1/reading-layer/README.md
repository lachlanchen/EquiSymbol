# Reading a mark together with its neighbours

[Use the reader](use.md) · [Free language answers](transfer/) · [Method](method.md) · [Coding argument](geometry.md)

A single printed rectangle can stand for two different characters. In one development face, 211 small images each had multiple readings. The nearest reference row got 15,997 of 456,150 occurrences of those ambiguous shapes right. With a context of up to 192 positions, a reader with four shared tables got 456,005 right. It keeps the original rectangles. A suggested reading is an additional address that can be discarded.

![Four observations and their candidates](browser/reading.png)

## How much could the output layer shrink?

We trained three readers on the same 174,129,338 positions from 312,339 training episodes, in 234,930 families from 11 collections. These were renderings of the language segments in the native assistant corpus. We varied placement, width, focus, contrast and cropping and masked one observation in 25. Each update included 256 extra one-letter queries to keep rare labels in circulation. There were 181,788,543 supervised positions and 30,081 updates per model. The [order](order.json) and [fitted states](choice.json) record the shared stream and the draw hashes.

All three readers use the same 908,352-parameter [camera](../ancient/manuscripts/reading/adaptation/). Each glyph supplies a 128-value descriptor and a 16 × 16 thumbnail to a three-block transformer of width 192. A fixed lookup matrix, containing the mean direction of each label's training shapes, supplies the common visual scores. We compared three learned corrections to these scores. The dense reader has a row and bias for every label. The small reader combines four shared rows on the [193-element field](geometry.md). The third has the same small head and an extra training task using **only the visual tower** of Qwen3-VL-2B. We evaluated the last weights from one pass of each model.

| Reader | Output weights | Serving weights in contextual layer | Correct positions / 1,738,284 | Complete pieces / 15,554 | Training pass, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nearest mean direction | 0 | 0 | 889,358 (51.16%) | 286 | – |
| [Dense](dense-fit.json) | 6,724,120 | 7,946,200 | 1,732,560 (99.671%) | 12,382 | 330.4 |
| [Four tables](field-fit.json) | 148,996 | 1,371,076 | 1,732,089 (99.644%) | 12,038 | 351.7 |
| [Four tables with visual teacher](mentor-fit.json) | 148,996 | 1,371,076 | 1,731,837 (99.629%) | 11,536 | 366.1 |

The small reader gave up 471 correct positions and 344 complete pieces. The difference in position accuracy was −0.0271 percentage points (family bootstrap 95% interval −0.0415 to −0.0125). Our [selection rule](method.md) allowed a deficit of 0.25 percentage points, so the smaller independent model qualified. The teacher cost 13.68 s offline for features from block six of a frozen 406,957,056-parameter image tower. Its auxiliary map added 24,704 training weights. The position difference from the independent small head was −0.0145 points (−0.0343 to +0.0071). We removed the map at deployment. A different visual teacher or use of the same tower can have a different effect.

### Counting the whole path

* The readout shrank **45.13×**, the contextual reader **5.80×**. All 34,840 scores still enter the normalizer. The smaller reader trained more slowly. Full fitting times on one RTX 4090 D were 344.1, 362.2 and 375.8 s respectively. Peak allocated device memory was 2.02, 1.94 and 1.96 GB. [Feature extraction](features.json) was a separate 46.36 s job.
* The shared 34,840 × 128 reference contains 4,459,520 fixed values. Its file occupies 8,919,120 bytes, and the camera file occupies 3,654,024. Including those files and the respective 31,788,160 or 5,487,648 bytes for the contextual reader gives **44,361,304 versus 18,060,792 bytes**. The runtime also needs inventories, code, normalized buffers and activation space. It loads the reference into float32.
* Adding the same 79,524,480 language parameters gives 92,838,552 versus 86,263,428 scalars including the fixed reference. That reduction is **7.08%** on the specified reading and language path. A live desk can also carry segmentation, typefaces, retrieval, selection and illustration models. This count excludes them.

### What the high accuracy measures

We removed 3,078 pieces repeated in training and another 3,073 duplicates in development. The 2,580 remaining development families used Noto Sans CJK DemiLight. The [contact inventory](paint.json) has 130,066 training drawings in ten faces, 128,515 distinct bitmaps and 973 groups with multiple readings. The development face had 24,274 available drawings. Only 31 exactly repeated a training rendering, accounting for 255,022 positions. Among 1,482,370 positions with different supported renderings, the small reader got 1,477,070 right. All 892 uncovered positions count as errors. Earlier camera exposure to type, related fonts, repeated fragments and the large number of familiar spaces limit what this test can tell us about new pages.

The nearest-mean baseline uses a single averaged reference direction per character, with no neighbours and no learned correction. The gap measures the entire correction, including the additional thumbnail. The [transfer experiment](transfer/) includes a stronger independent camera on whole pages. There the new readout can lose badly. Even in the cleaner development material, 741 of 1,709,311 decisions at scores of at least 0.99 were wrong.

[Source count](sources.json) · [Independent recount](verification.json) · [Lean checks](../theory/four-lines.json) · [Optical reader](../../../radial/stream_optical_words.py) · [Training](../../../research/train_stream_reading_layer.py)
