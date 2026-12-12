# Reading long tilted lines

The [short-strip method](aperture/README.md) stops at 144 resampled pixels. Longer writing goes through layout analysis, which can split one sloping line or even infer a different page orientation. The [page test](pages-plan.md) already includes a small skew. Test a larger roll on ordinary images including the complete inputs of the original line panel.

## Challenge

Use every [line-panel input](optical-panel.json), including book and reprint material, in the supplied order. Derive PCG64 randomness from its PNG digest. Apply contrast and lighting change, a roll of 3° to 12° in either direction, up to three quarter-turns, mild blur and JPEG encoding. Preserve the full expanded rectangle. Use the same challenged image for all compared readers. Save original and altered file hashes and raw predictions privately. The supplied transformation is for diagnosis only.

First test the image path with the selected small-print and historical sequence models. Count complete strings without spaces, non-whitespace character edit rate (CER), orientation and row counts. The original digital, scanned, manually named and reprinted sources retain their different reference quality. The degraded set is a simulation. Do not present it as a measurement on phone photographs. If at least 10% of additional strings fail compared with unaltered images, allow a correction learned or estimated from the ink before layout. Evaluate the original, corrected, and known-roll diagnostic separately. Prohibit true roll, script, language and region counts as model inputs.

## Criteria

The correction may operate on candidate strips only. Require a relative CER reduction of at least 20% in the simulation, a positive lower 95% paired page bound for the complete-string gain (10,000 paired draws, PCG64 24312) and a median below 200 ms. In the clean line comparison allow at most a 0.005 CER increase on reprints and no loss exceeding two complete digital lines or headings from any book. Retain or improve overall matches on original book area controls and the count of complete typeset pages. Recheck earlier individual historical signs and modern strings, including simulated short captures and the new series of signs. Require no group to lose more than 0.5 percentage points of exact responses. If these conditions cannot be met keep the current path. Use one low-priority CPU core, 4 GiB, 45 minutes and zero swap per pass. Report once on the other line split only after the final optical decision.
