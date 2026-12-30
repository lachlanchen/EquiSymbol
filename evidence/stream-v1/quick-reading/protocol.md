# Read first, cut on demand

A line camera assigns each mark a proposed bitmap and a rectangle in the original picture. An unknown mark is already its own cut. Today the application also constructs the raw cut of every recognised mark, serialises a history of the page and measures repeated shapes again before reading. A short answer needs a few of these rectangles. Keep all of them addressable and test whether the cost of constructing them can follow the reader's attention.

## One change, with an intermediate control

Keep the published [Lines reader and page order](../screen-energy/), from line recognition through the start, end, bank, probability and stopping decisions. The change concerns the representation of the source. Run the same frozen networks on the same device with the same graph setting.

* **Eager** uses the existing application, including complete preparation of a page and its question.
* **Deferred** keeps an immutable page snapshot, rectangle table and the complete proposal. Materialise the original marks at the chosen addresses. Keep the old preparation of the proposal.
* **Indexed** also maps anonymous cell identities straight to the reader's fixed measurements and physical equality classes. Respect unknown cuts and duplicate bitmaps. Compute new measurements as before for unregistered cells. No earlier request or recognised string may supply evidence.

Only pictures take these shortcuts. Other entry paths must remain available. The reader must still be able to return *every* original mark to an editor, including marks with no Unicode reading.

## Falsification and cost

Use the original [render](../screen-energy/render.json) 6035fd991ad8bb0b3a957c7cd2f45734371b8614b29f74d0c5bde1f76906ba45 and [GPU answers](../screen-energy/lines.json) fb7f66775f0423197ae00b2eba62ae07ddbed83cc396342e279753cd76bcd359. No additional answers or truth labels for selection. Use four warmups, all 768 matched calls and all 192 displaced calls. Run eager, deferred and indexed in a balanced rotation over consecutive 16-paragraph blocks, repeating the full rotation three times so that each method occupies each position on every block. The four warmups run once per method before measurement. Never reuse a source encoding between calls. Use one loaded reader and a single RTX 4090D.

Measure from two encoded pictures through both answer packets, natural stop and display text, with GPU synchronisation. Record board energy for complete blocks with the existing meter. Exclude I/O, loading, trace verification and optional export from the request clock. Report block total ratios on 768 intact calls, also on 192 displaced calls, and medians and 95th percentiles. Resample matched paragraph blocks 10,000 times with PCG64(30270130), pooling all repeats of a block, reporting ordinary 95% percentile intervals. Check a CPU deployment separately on the first eight paragraphs per corpus and four warmups, using the same layouts, both questions, the displaced control and one pass per method. Compare to *its own* eager run. Report CPU to GPU differences. No GPU energy claim from any CPU run.

Check availability, complete original and proposed answer bytes, displayed answer, positions, rectangles, question and page proposals, every box, and observed probabilities on every pass. Compare the GPU control to the earlier release. With the first paragraph per block, additionally retrieve all raw and proposed cuts on both fields for the first question in both layouts and time this separate access. Check one two-question exchange in both layouts per block against eager. Preserve all mismatches. Check physical aliases and unknowns separately with fixtures. No training or adjustment to a score, model, confidence threshold, camera or picture. None of the published correctness scores transfer across a changed physical decision.

Recommend the indexed implementation as an optional screen reader only if there are zero changed answers, boxes, marks or availability and maximum absolute probability difference is at most 0.00001 against each same-device control, and the lower intact GPU speed ratio exceeds 1.1. Otherwise keep the original. Report power and CPU effects even if unfavourable. This measures short English printed questions. No extrapolation to full documents, other scripts or general language generation. One simultaneous job, one CPU core, at most 16 GiB host memory, no swap, 23 GiB allocated GPU memory, 2 GiB added storage and 100 minutes total.
