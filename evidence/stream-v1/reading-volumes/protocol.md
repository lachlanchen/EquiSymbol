# Can a reader find the right passage in a new volume and answer from it?

This is a prospective end-to-end test of one book interface. The first [search with copies](../glyph-concordance/) reuses familiar libraries. There are no illustrations or English entry titles to match here. Each volume contains parallel passages of natural language. We use the already registered [Belebele evaluation](../parallel-pages/) to fix the material and limit exposure to the answer key.

## When to run

Register this protocol before any generation on the three new libraries and before judging retrieval with copies. Proceed only after the primary copied-glyph reader meets its registered joint search and writing criterion and the [compact index](../glyph-concordance/index.md) reproduces every original score and path. Otherwise withhold that search mode from the app and report the failed prerequisite. The separate supplied-page Belebele comparison continues regardless. Run this experiment only after its predictions have closed. Leave the intervention, language versions and training unchanged.

## Public interface

Each of English, simplified Chinese and traditional Chinese gets one folder. Take every article admitted by the parallel selection, in that order, with both assigned questions, aiming at 96 articles in each language. Render the entire passage as a single PNG with the same printer as the supplied-page experiment. Print the full first-order question including the four alternatives and answer instruction as a second image. Keep all images byte-identical to the other experiment at the printer, before reader-specific resizing. No label, rank hint, answer or passage ID enters the model. File names are sequential integers. No new article filtering, no DRCD, no font changes or special interface settings per script.

Run the actual local volume reader, including the ordinary visual projection, page calibration, anonymous glyph copies, compression, retrieval and [Ink](../ink-prediction/) answer writer on the same 8B backbone. For each question the three prescribed views are

* **Corrected**. Select from all pages with the calibrated image score alone.
* **Copies**. Add the ordered glyph search. Use the compact local volume index at the standard page and question limits. A cached copy belongs to the entire volume and is created before presenting any question.
* **Given**. Pass the original source image directly to the same writer. This measures the cost of finding a page.

Use one call at a time through the production library. Apply no lexical shortcuts and accept no page supplied by the questioner for the first two methods. Discard dialogue history between calls. Show each selected original image and untouched question to the writer, with the ordinary task instruction only. Write once per unique pair of actual image inputs, reusing the output only if both images and all writing settings agree exactly. Retain and verify any identical images at different addresses. Emit at most 16 native decisions, keeping visible glyphs, stop, marks, original source and question, selected addresses, rank arrays and winning intervals. Check time per stage, cache size, peaks and board energy. Report cold indexing and time per question separately. Run on one 4090 D (94% allocator fraction, one CPU, ≤20 GiB host, zero swap). Allow up to six hours each for indexing and generation and at most two hours per CPU closure at 12 GiB, with resumable immutable output blocks. A damaged cache or wrong source hash stops the run.

## Outcomes

Freeze all outputs before rejoining labels. A correct response uses the exact letter and stopping rule of the parallel-pages study. Neither a correct guess on a different page nor a correct page with a wrong answer counts for joint success. A pair requires both questions. The main outcome is joint success on the pair, averaged over the three versions of each article. Require the paired 95% lower limit for Copies minus Corrected to exceed zero, and retain at least half of the Given pairs in each edition (fail for an empty denominator). Report retrieval separately, individual responses, all six joint successes on an article, both methods' paired gains and losses by script and pooled, caps, repeated pages and full denominator. Use 10,000 PCG64(1261212) whole-article resamples keeping languages, questions and methods together, with percentile limits. Recount from the actual page, path and output files. Publish aggregates, hashes and programs only. This is a search and multiple-choice test. It cannot establish unconstrained writing, absence from backbone training or equal performance at equal speed.

The original questions are credited to the [Belebele authors](https://arxiv.org/abs/2308.16884) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [version and exposure checks](../parallel-pages/protocol.md).
