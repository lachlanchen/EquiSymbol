# Quoting a drawing from a scan

A photograph of an entire page and a separate printed question go in. Each output glyph can be a rectangle cut directly from that photograph. No one marks the target column or supplies a book identifier. The test uses 64 additional pages from two familiar histories of Chinese characters. A model reviewed the published drawings and their labels before generation. There was no separate human review.

The camera found a usable column on 62 pages. Its 432 returned regions matched 432 of 448 reference drawings at intersection over union of at least one half. The compact caption network read 428 of those labels. The two failed pages remain in every comparison.

### A small question reader outperformed the language writer

| Reader and label view | Second edition /192 | Supplement /192 | All /384 |
|---|---:|---:|---:|
| [Compact reader](../whole/), whole-answer probability | 159 | 167 | **326** |
| Illustrated writer, horizontal caption pictures | 66 | 64 | 130 |
| Vertical caption pictures | 61 | 55 | 116 |
| Printed predictions of the caption classifier | 70 | 64 | 134 |
| Entire rows moved to new numbers | 46 | 57 | 103 |
| Caption pictures moved away from their drawings | 6 | 5 | 11 |

Credit requires all original drawings in order, with a stop. Questions can ask for one, two or three forms. An omitted stage does not require a substitute. The compact reader got 14/22 empty replies right, the horizontal writer none. The latter lost 213 answers and gained 17 compared with the compact reader. Its paired difference was −51.0 percentage points (95% page interval −57.8 to −43.8). Moving only the captions hurt performance by 31.0 points. The writer used the captions but did not meet the release criteria. Reordering means moving rows in the view, without rotating the input photo.

### The right picture with the wrong words

For 128 requests for a caption and a drawing, the mixed writer returned the correct picture 107 times with horizontal labels. It got the two output types in order 53 times and the caption spelling right **zero** times. Vertical and reprinted labels also yielded no complete replies. The compact model above only answers drawing queries.

The compact path uses 237,813 fitted values including the camera. Median selection time was 32 ms for six pictured questions on one CPU after camera and question preparation. On a single RTX 4090 D the corresponding time was 607 ms for the horizontal writer with 2,140,145,373 fitted values loaded, including both output adapters. These figures use different processors and exclude setup. They do not measure a general speed advantage. In [eight browser calls](browser.json) all stops and seven answer packets matched the batched calls. The interface also fed every returned stream back as an input.

[Selection](sources.json) · [Reference scope](review.json) · [Protocol](protocol.md) · [Camera and commands](method.md) · [Archived output hashes](freeze.json) · [Outcomes, intervals and costs](result.json) · [Browser controls](desk.md). The source pages, crops, per-page readings and returned streams stay local.
