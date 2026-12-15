# Can an unknown font be read from its partner?

The [earlier matcher](../../link/) linked marks across two typefaces. Its English selections improved, but it still returned just ten of 124 complete answers when the passage changed face. The original question and the newly printed passage continued to look different to the reader. Here the intervention concerns **the image a layer sees**, conditional on exactly the same links and layout.

This follows work on [text rendering](https://aclanthology.org/2023.emnlp-main.628/), [multilingual visual pretraining](https://aclanthology.org/2025.emnlp-main.1504/) and [spatial cues in pixel text](https://aclanthology.org/2026.emnlp-main.2412/). The new comparison has no stored cross-font dictionary. Every proposed substitute must already occur inside the current input.

## Which image should the reader use?

Keep the [More](../) fit, trained on two prints of Chinese questions and on English. Its 381,666 coefficients plus the original 20,608-parameter matcher give 402,274 total. The matcher finds one-to-one correspondences between previously unmatched picture classes. It does so once on the original images. A class is one distinct source raster and its occurrences. Neither the output nor its address may depend on a textual label. At any selected address return the original ink, including unencoded marks.

Evaluate these fixed readings on every input.

1. **Raw** uses the original features and original identity relation.
2. **Links** uses the expanded relation for the ten run features only, keeping all physical measurements.
3. **Question** starts with Links and borrows each matched question picture wherever its passage counterpart occurs.
4. **Passage** borrows in the reverse direction, keeping the passage intact.
5. **Centre** uses the midpoint of the two 16 × 16 ink measurements at both ends of each added link. Each distinct image has equal weight, irrespective of repeats. This is the primary proposal.
6. **Rotated** shifts the matched partners as in the first study before computing both the midpoint and the geometry. If fewer than two links exist this control is identical by construction.

With endpoints $u,v$ in pixel space, the average of their squared discrepancies to $z$ equals $\|u-v\|^2/4+\|z-(u+v)/2\|^2$. The midpoint uniquely minimizes that average and also the larger squared discrepancy. Replacing just one end with its partner costs twice as much on average. These are geometric claims. The first nonlinear layer can change the ranking, and an incorrect correspondence can suppress a crucial distinction. Keeping the old identity relation for all unmatched marks prevents accidental equality of a midpoint with a third mark from creating a link.

## Images, controls and decisions

* Use all 498 English and 705 Chinese MLQA pages in the [additional collection](../../sources.md). Keep the same question and the original Pango passage. Change the passage to the [independent type](../../link/design.md) and, for Chinese, to that type with the same partial involution of simplified and traditional character forms. Before evaluation, reproduce all 776 original requests on the reserve articles. The other 374 English and 529 Chinese passages have been evaluated in their ordinary printing. Use their newly intervened images for a separate analysis. Report the two subsets and their union, keeping all eligible articles.
* Add both authentic print conditions on the 606 DRCD **development** questions from the matched study, preserving their original pairings and recorded exposure flags. No DRCD test data, no new labels and no training. Report these separately. This is a diagnostic on repeated corpora. It cannot qualify the open language model.
* Store only original question and passage addresses, ordered visual correspondences, score digests, selected addresses, actual returned pixels and costs until joint output closure. All source and result rows remain local. Verify the new inputs, including the independent group labels and exact question offsets, against the original sources. On the original and reserve prints compare Raw with More's old native records. Recompute every answer from the selected source cells. The independent comparison of the linked geometry uses direct diagonals with exact image equality, before the first label read in this study.
* Report exact interval at an accepted location, joint hits in original and changed print, individual gains and losses, the number of changed answers and direct byte equivalence. Use paired article draws, 10,000 using PCG64(604208) in sorted article order, with 95% percentile intervals. The same question and its variants stay together. The primary claim requires lower limits above zero for Centre minus Links, Raw and Rotated on the **newly intervened** independent-type MLQA pages in each language. On their same-print originals require the lower limit against Raw above −1 percentage point in both languages. Other results are descriptive. Failure leaves More unmodified, including its deployment. No combined vote or post hoc replacement.
* Use one host core, no GPU, at most 5 GiB of host memory and zero swap, up to 90 minutes per step. Time single requests with and without matching on the first 32 newly intervened independent-type pages per language, one warm round then four alternating rounds. Include thumbnail construction and actual returned images. Give total model coefficients, data bytes and wall time. Save the first gain and loss addresses locally for each language, if present.
