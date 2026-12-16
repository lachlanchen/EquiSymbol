# Reading a bundle as an ordered field of ink

[Question population and decisions](protocol.md) · [Pair predictor](training.md) · [Visual reader](../reading-transfer/training.md)

This specifies the inference path before validation, before fitting the pair models and before rendering the reserved panel. Neither the reader nor the index is fitted to these validation answers.

## Two ways of presenting the same sources

The digital route takes the authenticated glyph streams. Each 32 by 32 picture denotes its own shape. The index compares shapes without their names. The language reader uses its frozen camera observations, including its full lookup table wherever already compiled and validated. A new picture always passes through the optical encoder.

For the print route use one uncut grayscale PNG for every original article on the reserved 256 requests. Use the same [proportional compositor](../../../research/answer_transfer/printer.py) as the earlier page comparison, with Liberation Serif Regular at 28 pixels, a 1,020 pixel text column, 24 pixel outer margins and baselines separated by 44 pixels. Begin the heading and the body on separate lines, breaking at whitespace where possible. Fall back to Noto Serif CJK at the same size for individual unavailable marks, and to the original digital glyph in a 28 pixel square if neither face can draw it. Count every fallback. Never re-render a page to correct a recognition error.

Pass each PNG to the original Joint line camera. Its first detected line becomes the title. All later lines, including spillover from a long heading, form the body. A failed page stays as an empty document. Keep the printed route's question in the same anonymous digital stream as before. An erased question removes all its index runs, all its optical values and all question-to-source matches in the reader. Keep question length and positions. Use no intrinsic title label, word spelling or known answer to correct the detector.

## Answer addresses

Use Linked, Individual and Coverage from the pair study. Use a fourth condition that reads every document in the given order. The fifth condition runs Linked with the question erased at both stages. On a pair read the two selected articles in their original order. Insert one white cell between title and body and one between successive documents. A separator between articles cannot begin, end or lie within an answer. Preserve all other sites of the selected sources. Do not trim output or remove guessed punctuation.

Use the final Interaction reader in all five conditions. Score every interval of one through 96 marks contained in one article. Each field of view contains the same question followed by up to 960 minus the question length in source marks. Advance by the largest multiple of four that still guarantees coverage of every eligible interval. Combine the unnormalized masses for one address by arithmetic mean over all views containing it. Choose the largest mean, breaking ties by earliest position then shorter length. The returned glyphs come from the working visual stream. Retain their original cells and addresses alongside them. Project the chosen working glyphs to scalars using only the visual spelling model, taking the most likely spelling without thresholding. Do not send those names back to the ranker or the reader.

A question that leaves insufficient room for all legal intervals or a selection with no page marks has no answer. Keep its row. No free generator, second reading with the parent, answer alternatives, stopping filters or special responses to comparisons enter this trial. Pair probes always keep the two predicted article addresses even when the subsequent reader fails. The all-document reference has no pair prediction.

## Measurement

On one RTX 4090 D use FP32 reader weights and deterministic winner order. Preserve the processor, model, camera, spelling layer, image table and learned parameter inventories separately. Use a bounded batch of fields within each request. Include the cost to build matching features, the index, reading, the transfer to the host and spelling of the answer. Count shared image preparation for each route to which it contributes, including all distractors. Time from a prepared input glyph stream or encoded page images. Charge the same visual preparation to all arms when reused and report that component separately. Exclude offline typography and source archiving. Do not store answers for reuse in another arm.

Report failures, coverage, support pair accuracy, answer exact match and F1, and joint successes as specified in the original design. Use the [official answer normalization](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py), including its special scoring of comparisons and empty strings. Missing answers receive zero. For ambiguity in support labels, require exactly two distinct, uniquely addressed titles for a pair to receive credit. Report any ambiguity and retain the original denominator. Report throughput separately from speed on single short questions. Do not infer performance on unconstrained conversation from either experiment.
