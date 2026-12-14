# Can a fixed physical cell carry a language action without an inventory?

[Direct projection](../expansion/) · [Error localization](../expansion/transfer/breaks.json) · [Prior reader](../)

Replacing the lists at English passage cells with a wrong token count left 312 of 1,173 original token edits. Replacing those at cells with a correct count left 871. The count correction also gives the token identities on those cells. It need not preserve the bytes supplied by nearby cells. We used the development result to plan the following training run.

## Model

Predict exactly one scalar per physical input cell in the known-script reading. Keep its original raster, source position and line in parallel. An unfamiliar drawing has no obligation to have a textual reading. A guessed scalar is an optional projection for the language model. It never overwrites the drawing.

The scalar range from 0 through 0x10FFFF, excluding 0xD800 through 0xDFFF, contains exactly 1,112,064 entries. After closing that gap they form a Cartesian product of 181, 96 and 64 choices. Each complete address has the same capacity and exactly one inverse. The hypothesis is that locally predicted digits recover the proper sequence length without the cost of an inventory of specific pictures. Assign three categorical laws to each input cell. Their product is normalized and the tuple of their first modes gives the smallest joint mode. Digit choices in one prediction are conditionally independent, which may cause unlikely combinations. The uniform law is possible and learned frequencies are unrestricted within each factor. No assertion of equal pairwise distance for the product.

Start from the contextual layers of the four-table system trained on the same training split. Remove both the previous character head and every visual reference prototype. Retain the frozen camera input with the same thumbnails. A local residual adapter can combine the contextual states with the observed details. Sum the three cross-entropies per labelled position. Use the original complete schedule of 30,081 batches, including the supervised single-glyph presentations. No reference-only glyph, source name or unknown label may supervise training. Fit a single terminal state. Compare with the original 34,840-entry four-table model, and report trained and fixed storage separately. Report the total model including the same language backbone used in both.

## Evaluation

Measure exact physical cell rate on the [same development roster](../sources.json), all-position and missing-position sensitivities, completely read pieces, byte and native token edits, and the previous direct language-slot winner. Report the test on physical cells that had no supervised label separately. Also test both printed fields, typed questions, exchanged sources, both types of automatic page cuts, and the same 256 translations under the [same controls](../expansion/transfer/design.md). Only the predicted scalar sequence for each isolated field is passed to the existing byte tokenizer. The native assistant receives its usual roles and no answer choices. Authenticate all actual original output pictures and stops, including any invalid UTF-8 or clipping, before assessment.

For an optional interface require at least 99% covered cells, fewer total reader values than four-table including its fixed prototypes, and the same reading and translation thresholds as the previous trial (both languages within three fully correct articles and .02 chrF2, both better than source exchange). Use the common paired intervals, 10,000 draws. Leave the default unchanged pending fresh evidence. If the compact reader fails, separate unused and ambiguous shape addresses from common character mistakes before selecting an additional intervention. No independent generalization claim from the reused measurements.

Use at most one 4090 D, 21 GiB allocated, two host cores, 20 GiB host memory, four hours for training and three for generation. Use one CPU with at most 5 GiB for each verification. No swap.
