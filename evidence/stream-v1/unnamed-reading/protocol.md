# When a letter has a picture but no name

A spelling mistake can remove a date, price or unfamiliar name. The [page reader](../page-memory/) already returns a strip of observed marks as well as its proposed reading. That does not establish whether it can **read with** a mark that has no name. Test the trained Page model with the ordinary input layer exposed, without changing the training, the learned choice of camera or the answer policy. Register before training Page and before the scan answer comparisons. Neither editorial changes nor manual crops are needed in normal use.

## Enrollment and intervention

Use the earlier 256 [DocVQA](https://arxiv.org/abs/2007.00398) timing requests, one per source document. Do not open new answer keys. Replay each on the GPU from the uncut picture, checking the original location and the answer against the released Page reader. Require the original stop, spelling and the measured and proposed images, irrespective of recognition success. Include all 256 in the report. Only a returned interval from the document camera with an ordinary proposed ASCII letter or digit is eligible. Choose its first such site. Take the directly observed source rectangle there. A crop identical to a member of the 95-entry scan palette is ineligible. Use no answer-key or quality selection.

Create new fields with just one replacement in the intermediate stream. Leave the printed question, geometry, all other marks and physical source untouched. Reread normally. Use an independent copy of the first field for each condition.

* **Same.** Put back the same proposed glyph at the chosen site. The editor resets local confidence even on this sham edit.
* **Own.** Give the actual image cut at that site, with all labels stripped. The eye can see it. The known spelling is unavailable.
* **Next.** Give the next mark cyclically in 0–9, a–z or A–Z in the reader's palette.
* **Elsewhere.** Select a letter or digit outside the original answer with an out-of-palette physical crop. Minimize distance in stream order to the chosen site, then take the lower address. Repeat Same and Own at that site.
* **Foreign.** Give the other site's actual crop at the inside site. Use the same outside site even if its ink looks similar. Record the number of identical crops.

If the other site is missing, report the last three reruns as unavailable. Reversing a replacement must restore the earlier stream. Save the actual outputs, intervals, visible evidence, projections and content hashes, not only the chosen positions. Check each returned strip against its proposed field and each observed strip against its original field. Where an inserted unknown is selected, require that exact crop in its correct position in the new answer and a hole there in the text projection. A placeholder alone is a failure.

## Decisions and interpretation

The primary quantity is the fraction of eligible requests that still choose the identical interval on Own. Report that fraction, coverage of all 256, inclusion of the chosen site, stability on Same, and the change from Same to Own. Give the two outside arms and the change from Own to Foreign on their common cohort. Count a refusal after the intervention as an unstable reply. Include unconditional coverage and conditional proportions for all edits. Use paired percentile intervals, resampling requests with replacement within the denominator, 10,000 draws with PCG64 seed 20261227. Show earlier correct and incorrect answers separately only after fixing the edit records. Preserve all older credits.

Call placement robust to a single missing spelling on this panel only with at least 128 eligible questions, an Own estimate of at least 90%, a lower two-sided 95% bound above 80%, and no physical discrepancy. Otherwise retain the ordinary two-layer reply without recommending a change to recognition. This checks a local dependency on a predicted interval, even when the prediction is wrong. It is not a test of novel-script meaning, independent transfer, recovery of the correct character or an accuracy gain. Comparing Own to Foreign cannot separate ink, position of origin and character identity.

One active process at a time, one CPU and at most one RTX 4090 D, 19 GiB allocated device, 16 GiB host, zero process swap, at most 45 minutes for emission, 30 minutes on CPU for checking and 2 GiB added storage. The observations remain private. Publish aggregate counts and the executable test.
