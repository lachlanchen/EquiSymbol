# Which glyph did the reader intend to look up?

[Main experiment](protocol.md) · [Registration of the context laws](method.md) · [Earlier coordinate and change readers](../visible-subject/) · [Earlier illustrated reading service](../local-illustrations/)

## A page with no instructions about its layout

A subject crop already carries its appearance, but the crop may have come from the wrong position. The transfer experiment supplies each reader with the question photograph alone. It gives the reader no language, layout, heading, character codes, grouping, family or paired question. One comparison reuses the 1,024 earlier photographs. A second comparison uses the separately enrolled families with new wording. Freeze both sets of pictures before either language fit. Record the option of an unavailable entry even when a look-up reaches no page.

A new layer locates printed cells by seeking paths with little ink between successive shapes. It corrects tilt by maximising the concentration of horizontal projections. Its cut positions minimise a sum of costs for crossing ink, a penalty for changing the advance from 28 pixels, and a positive charge per cell. Only local advances are allowed. Horizontal start and end depend on the pixels. Dynamic programming searches the legal paths for the global minimum. This prior assumes the resolution of the established digital reader, approximately square type and lines of horizontal print. It does not presume a title or heading position.

An anonymous image at each proposed location is read against the earlier printed bank of 88,447 Han identities plus full-width punctuation and non-Han training characters. Shortlist by correlation of small patches over displacements, then compare at the original resolution. Use the earlier minimum correlation 0.82 and minimum distinct-name separation 0.017. Reject ambiguous templates. Require at least three legible Han characters and at least 40 percent of all proposed cells to be legible Han. If the page fails this check, defer all context rules to the earlier reader trained on a change between two pictures. This includes proportional English type. The reader does not receive the language tag.

## One question per call

Use the two earlier image-to-location networks, Coordinate and Change, each reading its chosen patch against the same complete Han bank with no general-language fallback. Use the compact direction and caption networks from the released optical reader for every condition. These weights remain fixed. These comparators therefore differ from the earlier general model which could spell a name after a failed fixation. Compare both pointers with all five readings of the new page.

* Uniform gives every eligible Han position the same weight. Ties select the earliest position throughout.
* Marginal ranks by negative log probability under the fitted unigram.
* Adjacent uses the two-sided Markov estimate.
* Assigned and Permuted use the two learned gap distributions.

The candidate set comprises the visually identified basic Han positions. All other positions, including unresolved ink, remain in the context. Use the majority recognised typeface for the two fitted models, with the sans face on a tie. The fitted private class for an unseen identity is divided among the missing basic Han characters. For the neural readings the visible cell enters through its matched 20 by 20 specimen or the open-class drawing. The ranked point always refers back to the photograph. No model sees a list of retrievable headings before choosing its point.

One shared page read is sufficient for a comparison. Do not share information between questions. Return the actual proposed crop as a glyph packet. Encode its proposed identity as a separate printed packet, decode this packet to open the edition, read the pictured captions, and emit the selected historical drawings as a further stream. Preserve all three, including empty results and wrong drawings. No text generator rewrites a question, chooses a historical image or corrects an order. Count the complete programme including the book, common fonts, physical alphabet and direction reader separately from learned parameters. Report shared-pass timing separately from any standalone latency.

## What counts

Check the raw photo, optical evidence, choices, physical packets, lookup, previous direction reading and complete written stream before joining the reference for either cohort. A credited available answer requires the correct heading and every requested image in the requested order with its stop. A credited missing answer requires the precise heading, a failed book lookup and no illustration. For both panels and both languages, report subject accuracy, correct sequences, correctly identified missing entries and the rate at which unavailable headings elicit an illustration. Report panel sizes, automatic routing, source coverage and errors in both orders. The direction and caption networks can still make mistakes on correctly identified subjects.

Use the [paired criteria](method.md) on the new panel only. Bootstrap 10,000 times with PCG64 seed 1200435, once over pairs and separately over phrasing groups. Repeat all requests from each sampled unit. Require the lower 95 percent percentile limits for Chinese subject accuracy to be positive against Coordinate and Marginal under both resamplings. Check for no loss in pooled available answers and correctly named unavailable entries against either earlier point reader. Require the false-illustration rate on missing entries to be at most 5 percent. Keep a failure as a research result. The registered rule, its fixed camera and the repeated panel cannot establish broad performance on prose or scans from unknown sources.
