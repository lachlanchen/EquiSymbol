# Which parts of a continuous page resemble the question?

In the [previous camera test](../../../visual-selection/camera/), automatic cuts could cover 186 of 192 English answers in clean print. The selector on unaltered cuts located four. Reprinting the provisional letters on the model's training grid raised that number to 88. A wrong reading may destroy an entire shared phrase. A repeated phrase presents a different problem. A model that counts its possible occurrences can overstate the chance of seeing it at least once.

## One page, two possible impressions per cell

Take the primary [shifted reader](../design.md) once its weights are final. For each cut consider two possible appearances. One is the original picture. The other is the shape of the single letter suggested by the original optical reader, set in the standard face. Give the latter the confidence the camera reported, clipped to [0,1]. A known synthetic space or line break has a deterministic impression. A missing, invalid or unsupported suggestion keeps its original appearance. A missing confidence gives that suggestion zero weight. Merge visually identical alternatives. This independent choice model describes uncertainty in features. Its probabilities are assumptions, with no claim of calibrated recognition errors.

1. Use the mean of the two observed 16 by 16 fields before applying the trained reader. Store all the input pictures intact. A typed question has one rendering. Match by equality of the shape and original RGBA bytes, without comparing text labels.
2. On each side of the field, replace the ten flags of shared runs of length 1, 2, 4, 8 and 16 by their exact means under the independent choices. For a window on the page, sum products once per **different** run in the question. For a run in the question, correct for the possibility of multiple or overlapping occurrences on the page. Enumerate possible first occurrences with their shorter compatible overlaps, following the correlation principle in [Guibas and Odlyzko (1981)](https://doi.org/10.1016/0097-3165(81)90005-4). Show how to calculate these features, including the spatially varying probabilities. Verify against exhaustive choices and a separate automaton.
3. Feed the resulting 274 measurements into the unchanged selector. Only the input measurements are averaged. The logits and decisions of a nonlinear model are not the averages of their individual realizations. Return the originals selected by the answer address. No rendered replacement can enter the answer.

Compare these six conditions using identical cuts and weights.

| Condition | Visual field | Match measurements |
| --- | --- | --- |
| Original | Actual cuts, including existing separators | Ordinary visual equality |
| Print | Hard reprint of each available suggestion | Ordinary equality |
| Colours | Mean | Hard reprint equality |
| Independent | Mean | Same page probabilities, question-side hits treated as independent even when they overlap |
| Marginal | Mean | Exact expectations on both sides |
| Erased | As Marginal with question field zero | All ten sharing terms zero, original lengths |

## Evidence and limits

Reuse all [172 MLQA articles](../../../visual-selection/camera/focus/) with the same authenticated automatic cuts, line joins and source addresses. The two questions per article stay in their original order. Use both clean and damaged renderings. Count an unsupported question, length greater than 960 or missing answer as a miss. Keep every predicted address and the original answer pixels before joining the character masks. Assess at least 90% of every requested letter's ink and at most 10% of each outsider, and separately require full ink and no outsider. Use the earlier convention for alternative occurrences. Compare to the earlier adapted readers and report feasible spans, changes from hard reprinting, article double successes, disagreements with the independence approximation and erased-question results. Check every exported picture against the original packet and replay the full photo path on the first article in each language in both renditions. Count all language and camera costs separately from the selector. These are rendered pages with controlled damage on a reused sample. They cannot establish generalization to a new book or a physical camera.

Average the four outcomes per article. Within each language use 10,000 paired article resamples with PCG64(821460). Marginal is primary. Require positive 95% lower bounds over Original, Print and Erased and a lower bound above −0.03 against the adapted native model on each language before considering automatic use. Treat a lack of changes from Independent as a limit on empirical benefits of correcting overlaps. A miss on any criterion leaves this as opt-in research. No alternative may substitute for the primary model. This study introduces no training, external model calls or new labels. Keep passages, images, glossary, prompts and response addresses private. Each phase is limited to a single CPU, 5 GiB, no swap, and 90 minutes.
