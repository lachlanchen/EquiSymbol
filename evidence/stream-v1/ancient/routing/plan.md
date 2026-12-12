# Which page goes to the column reader?

The general camera made 6,892 edits on 6,812 normalized characters of the [development scans](../diagnosis.json). A [localized reader](../selection.json) made 4,114. This advantage assumes the user has already supplied a page from the appropriate collection. We want one input path for text, photographs, form charts and streams, without a script selector.

Use the page image alone. Test the automatic decision before deploying it. Keep the [frozen 96-page reader](../freeze.json) and [alternative projection](../reading/plan.md) independent. Neither is fitted or tuned again here. This study may measure a benefit on the same 96 pages and cannot independently confirm a first comparison on new books.

## Decision statistic

Maintain priority for exact framed streams, the printed form chart reader, and attached specialist recognizers with an existing detection. Only on a remaining photograph, run the fixed learned cell detector and use the unaltered scale, cut, skew correction and order from the [development choice](../selection.json). Skip images less than 320 pixels along either side or 640 on the longer side, and proposals with fewer than 64 cells, fewer than four columns of six or more, or a median width to height ratio outside [0.6, 1.4]. This protects short questions and individual word images. Keep the original scan.

Count adjacent cell pairs in columns of at least six for which vertical centre spacing is 0.72 to 1.45 mean heights and horizontal centre discrepancy is under 0.25 mean widths. Sum the weaker of the two confidence scores for each such pair, divided by all proposed cells. This statistic measures regularity and has no dependence on a recognized letter. For extraction, leave all response parameters unchanged. A miss defers to the same previous camera.

## Enrollment and choice

Use all 24 development scans as positives and all 278 development images of the earlier [form-chart routing panel](../../book-plates/routing/sources.json) as controls. The controls include the original charts, other dictionaries, forms and typeset examples. Measure false positive behavior conservatively **before** protection by any earlier chart detector. Keep every control, even short vertical strips that should remain with the earlier reader. Do not use gold transcripts to fit weights. Choose the smallest cutoff among 0.25, 0.30, …, 0.85 admitting zero development controls, with score at or above the cutoff. If none works, disable the automatic switch. Require at least 18 of 24 development pages for an automatic release.

For measurement take the same 96 complete test scans and all 597 held images in splits `test`, `new`, `control` and `other` of the earlier panel. Keep these tests in their earlier groups. No data augmentation, question input, name, filename or metadata. Preserve source hashes and all decisions privately. Use one CPU core, at most 5 GiB host RAM, no swap or GPU, up to 90 minutes per phase. Recheck protection by the actual chart detector before claiming combined results. A false positive on a photo is counted even if the transcription appears plausible.

## Deployment

Require at least three quarters of the positive scans after earlier routing, zero unprotected false activations and intact earlier chart choices. Treat these counts as an engineering regression check, conditional on these panels. The small study cannot bound the rate of failure on all camera inputs. After **both** independent visual readings are closed, choose only a projection that passed its own earlier comparison. Replay the combined path on test scans, checking direct original cells and the previous reading on misses. Confirm a positive lower bound in paired equal-book error saving against both previous and exchanged outputs on the same draw schedule as the earlier test. Keep the general default if any condition fails. Do not change any earlier answer assessment.
