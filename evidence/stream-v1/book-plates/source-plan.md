# Can a reader keep the drawings on a dictionary page?

An [ordinary line reader](../optics/README.md) locates some words on 149 original pages. An important unit on a character-history page is the *drawing* of a character. A transcription such as a modern headword may simultaneously be a correct reading and a loss of the evidence. Most mark sequences in the earlier [historical recognition study](../heritage-plan.md) are composed from isolated files. The present test starts with complete scans. The reader must locate the marks, keep them as positioned glyphs and preserve their actual ink for reuse in an answer.

## Enrollment before annotation or inference

Use the existing file hashes and page-number partitions from the [original panel](../optical-panel.json). Numbers are one-based PDF addresses. The first remainder modulo 17 is development, zero is test and all others are training. No image or book page is published. Keep the supervised reader and individual records local. The selected books have recurrent typographic conventions. This is transfer to another page, with separate evidence for new editions or new scripts. It cannot establish transfer to an arbitrary layout.

| Book | Inclusive page range | Display units |
|---|---:|---|
| 汉字演变五百例, second edition | 22–512 | Drawn specimens in the script column |
| 汉字演变五百例及续编 | 600–1,040 | Same task in the later part of the composite, outside the first volume and damaged page |
| 细说汉字 | 42–590 | Specimens in the numbered heading strips |
| 汉字字源, 当代新说文解字 | 25–500 | Boxed head glyphs and the associated boxed forms |

In each range, rank page numbers by SHA-256 of the UTF-8 sequence "plate-scan-1/", the book key, a slash, and the decimal page number. Reserve the first **32 fitting, eight development and twelve test** pages per source. Give priority within the two validation partitions to pages outside the prior 149-page and corresponding development trials. Report any reused pages. On training pages only, append pages 89 and 192 in the second edition, 848 in the composite, 89 and 216 in 细说汉字, 89 and 276 in 汉字字源 if absent. These appeared during visual inspection of the formats. Also inspected page 89 of the composite, repeating the second edition example, and a table on page 89 of 图解汉字起源. Neither is eligible. Keep actual empty pages and broken scans. Deduplicate identical raster pages in test, development, training priority without refill. Use one view per image at 1,100 pixels wide. A network has no access to the PDF layer, page key, page number, box proposals from the annotation program, expected count, transcriptions or stage names.

Reserve 24 additional negatives from the previous test pages of the English books, eight per title in source page order. Treat every prediction there as a false positive. They are controls for unwanted activation, separately from the four target books. The existing 180 typeset test pages are also negative controls. No detector fitting on these controls.

## Reference rules

Label the visible, isolated specimens. The last form in a marked series may be contemporary. Keep it. Exclude cross-reference prose, stage labels, caption marks, page furniture, reproductions of artifacts and ordinary text. Exclude explanatory drawings outside the strip even if the same glyph occurs there. For parentheses enclosing *only* sign variants in their own slot keep a single box around the visible unit. Include the whole grouped unit where the publication shows alternate drawings together under a single number or stage. Preserve uncertain, unidentified and repeated drawings. Use a tight axis-aligned envelope around the strokes inside each specimen, without frame rules, labels or margins. A partial at a page edge is eligible if a specimen is identifiable. Mark ambiguous boundaries in the record. Report the count for each book.

Use private geometric tools and independent visual inspection to make the annotations. A training-only proposal algorithm can read rules, repeated structures or prior coordinates and use corrections. Review the development and test pages including misses and spurious boxes against their original scans before seeing detector predictions. Keep the original boxes, explicit exclusions, rechecks and intervention counts. These are machine annotations with model-based visual review, with the possibility of transcription and box errors. They are not expert ground truth. Freeze references before opening model outputs. Hash all files.

## Evaluation and scope

Use geometry from the current shipped glyph capture as the baseline. Compare a trainable layer on unmarked original pages, including pages with no signs. Give the raw layer all the original pixels. Report one-to-one matches at intersection over union ≥0.50 maximizing count, with total precision, recall, F1, hits on all items in a page with no extras, per-book and equal-book summaries and retention of the ink inside matched rectangles. Use a cyclic wrong-page control within each book with proportional rescaling. Shuffle only after closing all outputs. Compare F1 by paired resampling of complete pages within books, 10,000 percentile draws with PCG64(881201). Record actual time and parameter cost. Test image-only round trips and reference addressing. Correct location, transcription of a modern character, historical identification and semantic quality of a generated reply are different questions. Set architecture, budgets, development selection and recommendation criteria before the fit.

The layout problem is related to [DocLayNet](https://arxiv.org/abs/2206.01062) and point-based localization in [Objects as Points](https://arxiv.org/abs/1904.07850). These private reference marks are specific to historical dictionaries. Source collection uses one low-priority CPU core, up to 4 GiB, no swap and twenty minutes per pass.
