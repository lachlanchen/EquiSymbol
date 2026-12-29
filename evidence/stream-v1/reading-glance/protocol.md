# Reading more of the answer at a fixed image budget

A letter 24 pixels tall on a 2,048 by 16,384 page reaches the writer at about four pixels after uniform reduction to 896 square patches of side 32. The [earlier numerical exchange](../page-budget/) showed a substantial gain from a larger view. An alternative is to spend the same visual positions on the lines likely to contain the answer, keeping adjacent words. This comparison uses the [whole-page reader](../document-eye/reading.md) as a learned guide to a frozen writer. It is registered after source selection, before the optical and answering fits or any development predictions. The page reader has to work without the writer as well.

## One glance

At each original site take the Predict reader's probability of belonging to the answer. Do not supply its choice of characters, text or weak training annotation to the writer. A possible view takes a rectangle of width 16u and height 2ku at a multiple of u in both axes. Use integer pitches u = 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 pixels. The rectangle may extend into white beyond the photograph. It costs k of seven slots. Bands must not overlap vertically inside the source.

* Count a mark only if the view contains the original rectangle and half a mark height of context on all sides, truncated at the page edges. Its value is its membership probability times min(1, 64h/(24u)) squared with the minimum applied before squaring. Here h is its integer source height. This is a resolution proxy, not a calibrated probability of human legibility.
* Round each contribution to the nearest multiple of 2⁻²⁰. Maximize the sum at a cost of at most seven slots by weighted interval scheduling. Break ties in favour of more source area inside the photograph and use one deterministic scan order thereafter. Read the winning bands from top to bottom, sampling each into 1,024 by 128k pixels with a bicubic filter. Keep any unused space white. If no band has a positive primary score, use the ordinary page.
* Pass the resulting picture through the same image plane as a uniform view. The full-resolution colour page remains available for checking. An optional keyboard rendering and unrelated glyph names never enter view selection. Give the recurrence, its coverage assumptions, complexity, rounding and estimation errors. Independently verify on small exhaustive problems as well as the original payloads.

## Frozen comparison

Use all 256 questions in the [source reservation](../document-eye/reservation.json) `b68f256bebdf0387090b503703c5ef35209b21a88ecf1aed16a08bc12e889c16`. Keep the [compact reader's](../document-eye/application.md) original independent result. Use only original photographs, the pictured questions and the learned reader's own saved visual posteriors for the additional views. Rotate the order of conditions by question. Use one fixed 384-position view of the question, with identical original bitmaps for every arm. The only instruction is to answer briefly from the source. The request stays an image. Reuse the existing [visual output channel](../../../equisymbol/visual_dialogue/surface.py) with a maximum of 96 decisions, no retained conversation, repair, lookup, reranking or retry.

The writer is the published local Qwen3-VL-8B-Instruct with the frozen Ink update unless otherwise specified. It sees no OCR text, boxes, salience overlays or predicted answer. Compare

1. Predict-guided bands at 896 page positions.
2. The whole page at 896 and at 2,560 positions with the same writer.
3. Bands at 896 with the same eye and all site probabilities set to one.
4. Bands at 896 planned for the next question about the original picture. The writer still gets the original question.
5. Bands at 896 on the next picture, using the original question for both guide and writer.
6. The unadapted 8B model with the same pictured prompt and uniform 896-position page.

Store the original image, answer and decision hashes, actual stops, source and destination rectangles, grids, cost and raw replayable replies privately. Publish aggregate measurements and checksums. The original page benchmark and this trial reuse development questions. No tuning from either set of labels. Seal all views and answers before the added answer join. Compute normalized LCS F1, normalized exact and literal matches against the same ordered concatenation of original answers. Count incomplete or missing answers as zero. Report letter overlap as such. Do not present a partial match as a solved request.

Bootstrap whole questions with replacement, 10,000 paired draws from PCG64(512061), using the same draws across comparisons. For an application improvement require positive lower 95% percentile limits on LCS F1 over uniform 896, generic density, the mismatched planner and the exchanged picture with no drop in the number of complete exact answers from uniform 896. For a saving versus 2,560 require lower limits above −0.02 on both LCS F1 and normalized exact plus measured lower mean time including the guide. Report per-contrast intervals, raw gains and losses, all word counts and stop failures. Preserve the uniform route if the improvement criteria fail.

Bound application generation to three hours, 20 GiB host and one 4090 D, with one CPU core and no swap. Separate bounded CPU preparation and recount get up to two hours and 11 GiB each. Report encoder, framing, writer and cold model costs separately. Count the companion and the extra guide. Treat numerical position savings and measured end-to-end speed as separate quantities. Do not infer a general model speedup from the document comparison.
