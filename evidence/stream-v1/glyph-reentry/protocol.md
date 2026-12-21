# Can a reader check its reply against the marks in a photograph?

[What the reply can add](value.md) · [Prior spatial reader](../printed-address/protocol.md) · [Data sources](../printed-address/edition.json) · [Original writer](../ink-prediction/)

When a reader says that a bus carries a particular number, can it hand back the number **as it appears on that bus**? A word can occupy a fraction of a visual token. A generated reply and a rough map of the image may carry different information. We test the return from writing to vision on the original photographed words. This study uses the earlier evaluation roster. Its writer has already answered and the original answer packets are immutable.

## Intervention

Fit a visual detector on the photographs of the TextOCR training edition. Fit a matching network on printed exemplars paired with real word crops from these same photographs. An exemplar is a strip of actual glyphs. At inference the matcher receives pixels, not a token ID, an OCR string or a list of possible transcriptions. Use a learned embedding shared across the two forms of presentation. Train an additional fixed simplex prediction from the visual features to character positions for short printable training spellings. The primary search uses only the embedding, without turning a scene into a string.

The **same** detected locations compete under five conditions.

* **Combined** uses the original first-decision map and the writer's own answer glyphs.
* **Map** leaves out the glyphs. Both conditions see the same detections, probabilities and high-resolution source regions. This is the primary mechanistic comparison.
* **Reply** uses the generated glyphs without the map.
* **Transferred** keeps the map but substitutes the actual answer to the exchanged request on this picture. Use the preassigned donor in the spatial study even if the two replies coincide.
* **Image** uses only detection evidence, without either signal.

Preserve the original distributional rectangle and matched patch estimator as controls. Compare each of the five conditions and the old rectangle on the intact and exchanged questions. Return the rectangular glyph copied from the full-resolution original in every case. Preserve empty and unfinished replies. An unreadable, absent or blank reply supplies a neutral affinity. These tests concern localisation of a proposed answer. They cannot raise credit for its spelling.

## Enrollment

Use every accessible TextOCR 0.1 training photograph with a training annotation, at least one identifiable training word and an available original in the TextVQA archive. Check all TextVQA validation photos, including those that failed the original word criterion. Exclude identical ID and RGB content from the new training. Use only actual photographed words with positive-area polygons, nonempty normalised text and transcription other than the illegible marker. Keep the original TextVQA validation selection of 1,584 questions on 1,349 photos, including the narrower 1,159, the 608 words shorter than a patch row and the 159 same-image pairs. No original test answers or labels. Disclose any source failures and permit fitting only with at least 18,000 distinct training photographs and 400,000 word occurrences. Keep images, queries, annotations and answers private except separately credited public demonstrations.

No reference joins during inference. Freeze both views for **all** validation requests and check the archived pixels, geometric scores, model hashes and choice of crop before grading. After this freeze, perform a separate named-word retrieval test on the identical photos. Supply the majority spelling for each request in native glyphs instead of using a model reply. Score its first returned rectangle, report retrieval on training-unseen words, and disclose the difference in information. This second test is a direct search task. It never counts as a correct question answer.

## Decisions

Use the original overlap threshold, one half intersection over union with the unique matched annotation. Require the same naturally finished exact spelling as in the previous study for joint credit. Report mean overlap and both counts, gains, losses, proposal coverage, number of empty queries, and success conditional on a correct or incorrect spelling. For the 159 pairs report success on both original words and both reversed targets. Keep every case. Use 10,000 paired percentile draws of photograph groups in first appearance order with PCG64 seed 1200439.

Claim that reading back the answer improves grounding only if Combined has positive lower 95% limits against Map and Transferred on both location and joint credit. Require positive lower limits for location and joint credit over the earlier distributional rectangle, plus a positive lower limit on location over Image, for an optional second look in the application. Test whether the map contributes via the lower limit on location over Reply. Keep the old application unchanged on failure. Do not substitute a different condition after observing answers. For direct named-word retrieval require a positive lower limit over Image and both targets correct more often than both reversed on the disjoint pairs. Report results for the original public street and station examples without selecting new prompts.

## Implementation and budget

One new pair of terminal weight sets. Fix the exact architecture, schedule, image sizes, query rendering and equation for affinity before fitting. Optimisation development on training inputs only. Use a single 4090 D with up to 94% allocator budget, one host CPU, no swap, 20 GiB host limit for GPU work and at most four hours for each fit. One core, no swap, up to 16 GiB for preparation and two hours per CPU stage. No simultaneous heavy work. Keep setup, warm query cost, direct search, whole reader cost and full parameter counts distinct. Reusing original answer observations is allowed for controlled comparisons. Time a real serial execution from the photograph for the public application. A speed ratio for a smaller component makes no claim about the speed of the whole model.

## Relation to earlier work

[Neural Ctrl-F](https://arxiv.org/abs/1703.07645) jointly proposed regions and embedded words for historical manuscripts. [TextOCR](https://arxiv.org/abs/2105.05486) supplies photographed words. [Spatially aware multimodal transformers](https://arxiv.org/abs/2007.12146) use relations among visual entities to answer questions about scenes. Our test freezes an actual answering system and measures what its *issued glyphs* contribute to the selection of source ink after the answer has been written. The same visual search must accept a query from a user who already knows the word.
