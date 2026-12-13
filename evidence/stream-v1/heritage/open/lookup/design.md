# Asking about a drawing without spelling its name

The [earlier reader](../../../illustrated/) completed 128 of 128 illustrated questions given a modern name and 87 of 128 given a historical drawing. The drawing can carry the address of a document before its name is available in text. Does a direct association of sign directions with documents yield *complete illustrated replies*? Evaluate the answer, including wrong associations and failures to find a page.

## One sign, two other periods

Use the [existing test shapes](../../inventory.json) from Hanziyuan, OBIMD and EVOBC subject to their original terms. These shapes were previously tested in isolation. Use only the [training library](../../../shelf/) to supply facts and output images. Exclude the original two illustration panels, the three follow-up sets including the reserved set, and all [previous exclusions](../../../glyph-dialogue/design.md) used when choosing new typed requests. Exclude unstable normalized names, non-identical head aliases, conflicting periods, and duplicates of training drawings by physical RGBA or normalized 48-pixel field used by the writer. No filtered question may depend on a reader's predictions.

Require a Mandarin reading, a complete field on formation or analysis, a full uncropped source picture for each of **two stages other than the query stage**, and distinct images throughout the page. Exclude the mnemonic field as a target. Use one query per editorial family. Order the eligible test drawings by the SHA-256 of UTF-8 `ink-book/845001/` and their original binary shape digest, concatenated without whitespace. Retain the first representative per family, avoiding shared query or article images between cases. Reserve up to 256, prioritizing in order

1. Articles from families absent in the original editorial writer's 93,450 supervised training records and outside the typed panel.
2. An article enrolled for the [typed dialogue study](../../../glyph-dialogue/panel.json), now with a genuine input drawing.
3. The other eligible families.

Report all counts and overlaps with both writing fits. The primary result combines these three strata. At least 64 families and 32 on which the reader can find a page are required for any operational recommendation. Older pretraining, library and visual exposure remain possible. Do not label the entire panel as unseen families.

Rank the requested periods by the SHA-256 of `ink-book/845002/`, the drawing digest, a slash and the English stage key. Use the first two. Ask once in English and once in Chinese in reverse order, alternating the English order at each successive case. Use complete natural questions with no target character, transcription, source identifier, drawing index, or explicit answer field. Vary wording cyclically in each language. Seal the exact input PNGs, questions and separate reference records in advance. All strings and individual pictures stay local. Public evidence is limited to methods, hashes, counts and costs.

## Interventions

The [new reader](../protocol.md) sees one PNG. The winning compressed direction in the full dictionary retrieves its prelinked record, if present. At recognition time, the input has no spelling or metadata. The index can be built once from historical training labels and the library. No free title generation, question parsing, supply of the intended article or choice among writings is allowed for this route. Keep the actual similarity, confidence and calibrated historical rejection rule from development. Keep the original picture on both acceptance and rejection. A rejected query can display the input alone. It never earns an illustrated answer.

Measure four conditions.

* **Earlier eye** uses the original archived first choice for exactly that drawing to consult the same library. It gets the same advantage of direct document access. This isolates recognition under the change of eye.
* **New eye** uses the new model's first choice and the same library access. Also report it with the preset confidence rule.
* **Other sign** uses the next case cyclically with another family and the same query period, falling back to the next other family if needed. Keep the original question and target. The lookup cannot use the question. Also check a fresh physical rendering with white margins, inverted polarity and nearest-neighbour twofold enlargement. Report its effect on retrieval separately.
* **Supplied** gives the correct page and is an upper reference for page access. Never ask either reader for an alternative when the first request fails.

The primary writer is the frozen [native pointer model](../../../illustrated/choice.json) with 256 greedy actions. Independently measure the compact [partner writer](../../../glyph-dialogue/training.md) without its large visual tower on the same pages and questions. Use the usual reply length in each system. Bind the implementation and any batching before predicting. Both models see the question and a single article through the same interface in every condition. Memoize duplicated inputs by the whole visible question and document identity, retaining all logical outcomes. An absent document gives a failed answer. Retain caps, malformed outputs, lookup mismatches and incorrect clauses.

## Outcome and action

Per question, require the exact intended page, modern character, tone-marked reading, two correct RGBA pictures in the requested order with no extras or malformed markers, valid output and a natural end. Also require the target numbered quotation in a separate stricter count. These are literal criteria. They leave free interpretation and dating of the input ungraded. Report coverage, precision among accepted, wrong answers, missing outputs, results by language, and the number of families with two complete replies. Compute paired differences by resampling whole families, 10,000 percentile draws with PCG64 seed 845003. Use both replies together for the main contrasts. Release the choices and stats only after freezing both writers' replies.

For recommending direct visual consultation in the interface, require at least 90% correct record retrieval among accepted, at least 40% coverage and at least 80% complete answers among accepted with the native writer. Require the lower limit against swapped drawings to be positive. Require a positive lower limit over the earlier eye to claim improved replies. Report the smaller partner's results separately. No replacement of general image reading, manuscript retrieval, or the calibrated camera based on this sample. If the criteria fail, diagnose wrong routes separately from writing failures and retain a research-only command. A prediction from this collection does not identify an unattested ancient character or certify an origin story.

Use at most one 4090 D serially, 21 GiB allocated, 20 GiB host, two cores, 4 hours per writer. CPU preparation, reading and evaluation use one core, 5 GiB host and two hours per process. No swap. No new fit outside the independent [paired training plan](../plan.md).
