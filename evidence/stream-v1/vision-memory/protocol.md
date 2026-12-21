# Can questions share page features while the language calculation stays intact?

[Earlier comparison](../independent-reading/) · [Fixed single-call reader](../reader-access/) · [Whole-image training reuse](../../../research/paired_fields/reuse.py)

Saving a causal prefix changed 64 visible responses among 1,260 questions and changed every attention array. Saving the unencoded samples preserved all outputs, but encoded the same image again for every question. Test a third boundary between vision and language. Reuse the **visual encoder outputs** for one page while recomputing the whole language prompt. Keep the same spatial positions, early vision residuals, question, causal computation, page reader, glyph feedback and stopping rule. Do not store questions, decoder state or replies between calls.

## Two fixed treatments

* **Together**. Reuse visual features only for calls whose sole image is this page. If the question also contributes an image, use the original joint visual pass over all images. This is the conservative design. A hit requires the same page tensor and grid. Hold one page entry, even when intervening questions include other pictures.
* **Separate**. Encode the page once and each visual question separately. Reassemble the final and every intermediate sequence of visual features in their original order, before any language computation. This uses the independence across images of the pretrained tower in exact arithmetic. Separate kernels may behave differently in finite precision.

Compare against the previously approved **Prepared** method that shares the unencoded visual samples only. The language model and camera are frozen. Each opening is private to a page. A new or edited page starts a new opening and leaving a scope releases memory. No early exit or automatic fallback from one treatment to the other. The original reader stays available. The split causal prefix remains excluded.

## Evaluation fixed before trials

Use the same 210 pages, including all 1,260 typed, pictured and exchanged requests in the [prior roster](../follow-ink/service.md) on one RTX 4090 D. Score against the original single-call records. Record agreement on all emitted marks, visible output, ties, feedback, end, grid, attention weights and maximal locations. Check reversed question order on the first two pages per language. Verify a fresh page after an edit. On the first two pages in each language also compare the final and early visual tensors against a joint visual pass on the actual samples, outside the timed experiment. These are engineering measurements on reused pages.

Measure the same 32 pages, two questions each, each typed and pictured. Alternate the order of reading methods forward and backward over four passes after warming each method. Report median seconds including each opening, first reply per page, later replies and whole-board energy, peak GPU allocation and retained cache bytes. Report physical page encodings, question images and logical uses. Separately time the two typed questions on these pages, retaining both first replies and subsequent replies. Preserve the first-pass reading order of the original timing panel. Both timing panels start after the optical stage. No speed claim for a fresh photograph.

A recommendation requires exact agreement on every record **and** every map, stable delivery in all four passes, and a shorter median than Prepared on the mixed panel. Otherwise retain Prepared. If both pass, prefer the smaller mixed elapsed time. Neither method should be interpreted as a change to answer quality or trainable capacity. Keep every result. Use one GPU with at most 19 GiB allocated, one core and 20 GiB resident host limit, zero swap and at most 90 minutes. No tuning on failures.
