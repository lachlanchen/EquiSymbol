# A question about the model's own pictures

[Run the reader](usage.md) · [中文操作](usage.md#中文操作) · [All 24 answers](#original-files) · [Measurements and bindings](browser.json) · [Automated visit](../../../research/visual_values/visit.py)

**Try this without uploading an image.** Choose Illustrate and ask “Show the earliest and latest forms of 水 in the atlas. What difference can you see?” This was the answer in a clean installation.

[![The two returned drawings and the original explanation of water](desk/water-paragraph/sheet.png)](desk/english-water.png)

The first drawing is the [oracle-bone form](https://commons.wikimedia.org/wiki/File:水-oracle.svg) and the second the [seal form](https://commons.wikimedia.org/wiki/File:水-seal.svg). Both are modern, public-domain redrawings from Wikimedia Commons. Earliest and latest refer to the three rows of this atlas. The reader returned the right two images. Its account of “three wavy lines” misses the small marks on either side of the first drawing. [The Chinese request](desk/original-chinese.png) returned just the two drawings, leaving out the requested comparison.

## What came back into the model?

* **The whole answer as an image.** We sent the entire displayed answer, including the English explanation, to the camera. No past transcript, cell list or bounding boxes went with it. Asked in Chinese which scripts the explanation named, the [reader answered 甲骨文、篆书](desk/from-print-paragraph/sheet.png) in that order. [Browser view](desk/reader-view.png)
* **Only the two drawings.** We sent the same two marks without their captions, in their original order. The response began with both drawings. The model identified the first as 火, although both belong to 水. [Reorder the marks on desktop](desk/drawing-order.png) or [on a phone](desk/drawing-phone.png). The screenshots show an unsubmitted three-cell edit. The saved answer below uses the two original marks.

[![Incorrect anonymous identification of fire in an answer about two forms of water](desk/explain-paragraph/sheet.png)](desk/explain.eqg)

## What can the camera isolate?

The [pictured parcel passage](../reading-desk/parcel-zh-1.png) gave 80 regions. The first two came from boxes (23, 24, 56, 61) and (56, 24, 87, 61). We selected the first, second and first again. The desktop sent these three original crops to a fresh question, removing the rest of the page. The answer returned their pixels intact, identified 这、件、这 and located the repetition.

[![Select two automatically extracted cells and repeat the first](desk/regions.png)](desk/regions.png)

[![Three original printed marks and the answer to a position question](desk/selected-paragraph/sheet.png)](desk/selected.eqg)

## Conversation and controls

“Two trains leave at 09:15 and 09:43. How many minutes apart? Give only the number.” The answer was **28**. “If the later train is delayed by ten minutes, how many minutes apart now? Give just the number.” Line, Level and Detail all answered **38** with the previous conversation retained. The Line command and browser, as well as equivalent input through text, vocabulary pieces and the glyph packet, produced the same 28. These checks use the selected examples above. On an open question about libraries and bookstores, [Detail](desk/detail-open-paragraph/sheet.png) described the library alone.

A fresh [479-file installation](../../../ilm-memory-files.txt) contained 379,453,081 bytes in addition to the locally cached backbone and external dependencies. The browser model loaded in 25.97 s. The scripted visit took 51.80 s after loading, including user-interface operations. Peak GPU allocation was 17.08 GiB. Each of the 24 replies ended with a stop. All 24 prints and cut lists recreated the downloadable packet exactly. We closed the loopback port after the test.

## Original files

The command in the [guide](usage.md) converts a downloaded sheet and cut list back into an EQG stream. The times below are the individual application measurements, excluding startup. Steps are writing decisions. Completeness of the packet says nothing about factual accuracy.

| Case | Writer | Seconds | Steps | Original files |
| --- | --- | ---: | ---: | --- |
| cells | line | 0.297 | 3 | [Printed answer](desk/cells-paragraph/sheet.png) · [Cuts](desk/cells-paragraph/cuts.json) · [Stream](desk/cells.eqg) |
| chinese-water | original | 0.608 | 7 | [Printed answer](desk/chinese-water-paragraph/sheet.png) · [Cuts](desk/chinese-water-paragraph/cuts.json) · [Stream](desk/chinese-water.eqg) |
| detail | detail | 0.371 | 3 | [Printed answer](desk/detail-paragraph/sheet.png) · [Cuts](desk/detail-paragraph/cuts.json) · [Stream](desk/detail.eqg) |
| detail-next | detail | 0.343 | 3 | [Printed answer](desk/detail-next-paragraph/sheet.png) · [Cuts](desk/detail-next-paragraph/cuts.json) · [Stream](desk/detail-next.eqg) |
| detail-open | detail | 0.887 | 22 | [Printed answer](desk/detail-open-paragraph/sheet.png) · [Cuts](desk/detail-open-paragraph/cuts.json) · [Stream](desk/detail-open.eqg) |
| detail-photo | detail | 0.382 | 2 | [Printed answer](desk/detail-photo-paragraph/sheet.png) · [Cuts](desk/detail-photo-paragraph/cuts.json) · [Stream](desk/detail-photo.eqg) |
| drawings | observe | 2.567 | 59 | [Printed answer](desk/drawings-paragraph/sheet.png) · [Cuts](desk/drawings-paragraph/cuts.json) · [Stream](desk/drawings.eqg) |
| explain | observe | 3.921 | 124 | [Printed answer](desk/explain-paragraph/sheet.png) · [Cuts](desk/explain-paragraph/cuts.json) · [Stream](desk/explain.eqg) |
| first | original | 0.881 | 3 | [Printed answer](desk/first-paragraph/sheet.png) · [Cuts](desk/first-paragraph/cuts.json) · [Stream](desk/first.eqg) |
| from-print | original | 0.506 | 7 | [Printed answer](desk/from-print-paragraph/sheet.png) · [Cuts](desk/from-print-paragraph/cuts.json) · [Stream](desk/from-print.eqg) |
| last | original | 0.344 | 3 | [Printed answer](desk/last-paragraph/sheet.png) · [Cuts](desk/last-paragraph/cuts.json) · [Stream](desk/last.eqg) |
| level | level | 0.378 | 3 | [Printed answer](desk/level-paragraph/sheet.png) · [Cuts](desk/level-paragraph/cuts.json) · [Stream](desk/level.eqg) |
| level-next | level | 0.319 | 3 | [Printed answer](desk/level-next-paragraph/sheet.png) · [Cuts](desk/level-next-paragraph/cuts.json) · [Stream](desk/level-next.eqg) |
| level-open | level | 1.109 | 31 | [Printed answer](desk/level-open-paragraph/sheet.png) · [Cuts](desk/level-open-paragraph/cuts.json) · [Stream](desk/level-open.eqg) |
| level-photo | level | 0.389 | 2 | [Printed answer](desk/level-photo-paragraph/sheet.png) · [Cuts](desk/level-photo-paragraph/cuts.json) · [Stream](desk/level-photo.eqg) |
| line | line | 0.602 | 3 | [Printed answer](desk/line-paragraph/sheet.png) · [Cuts](desk/line-paragraph/cuts.json) · [Stream](desk/line.eqg) |
| line-next | line | 0.438 | 3 | [Printed answer](desk/line-next-paragraph/sheet.png) · [Cuts](desk/line-next-paragraph/cuts.json) · [Stream](desk/line-next.eqg) |
| line-open | line | 1.940 | 47 | [Printed answer](desk/line-open-paragraph/sheet.png) · [Cuts](desk/line-open-paragraph/cuts.json) · [Stream](desk/line-open.eqg) |
| line-photo | line | 0.387 | 2 | [Printed answer](desk/line-photo-paragraph/sheet.png) · [Cuts](desk/line-photo-paragraph/cuts.json) · [Stream](desk/line-photo.eqg) |
| pieces | line | 0.423 | 3 | [Printed answer](desk/pieces-paragraph/sheet.png) · [Cuts](desk/pieces-paragraph/cuts.json) · [Stream](desk/pieces.eqg) |
| question-picture | line | 0.519 | 10 | [Printed answer](desk/question-picture-paragraph/sheet.png) · [Cuts](desk/question-picture-paragraph/cuts.json) · [Stream](desk/question-picture.eqg) |
| selected | observe | 2.116 | 50 | [Printed answer](desk/selected-paragraph/sheet.png) · [Cuts](desk/selected-paragraph/cuts.json) · [Stream](desk/selected.eqg) |
| spelling | line | 1.174 | 44 | [Printed answer](desk/spelling-paragraph/sheet.png) · [Cuts](desk/spelling-paragraph/cuts.json) · [Stream](desk/spelling.eqg) |
| water | original | 1.892 | 59 | [Printed answer](desk/water-paragraph/sheet.png) · [Cuts](desk/water-paragraph/cuts.json) · [Stream](desk/water.eqg) |
