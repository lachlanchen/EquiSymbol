# A copied strip can change while its feedback stays fixed

Our [earlier reader](../../replay/) saw the two endpoints, the unweighted mean picture and the width of a copied strip. Each of 44 interior reversals changed the printed reply. None changed the visible feedback or next decision. The original source page was held fixed. This limit matters when one edits a saved visual history. The order-sensitive encoder of a full page is a different path.

## One change

Use the [trained Shared pen](../shared/fit.json), retaining every weight, raw input and display pixel. Change **only the average** of a copied run and its saved-history counterpart. Write the one-dimensional index as i = 0 to n−1. Keep the endpoints as before, each with weight 1 in the average. Keep uniform weights for widths below four. For each interior i at width n ≥ 4, assign the weight

    1 + (2i − n + 1) / (4(n − 3)).

Divide the sum by n. Later marks have slightly more influence. Derive the worst-case separation of interchanged interior marks, a bound on the movement of the average and the optimality or limitations of this choice under its weight constraint. Retain an explicit counterexample if two different orders can still collide. The inputs to the operation are the actual 16 by 16 byte images used for feedback. Two distinct source glyphs can have the same byte image.

Test the same law in bulk on inclusive intervals, in one new generation step, and on an edited prefix reaching the language model again. Require the two endpoint channels, lengths, control flags and all short strips to retain their prior values. Require all summaries to stay within the physical range and the real bound up to rounding. Use exact integer numerators, a binary64 quotient and a binary32 final view for a long strip. Use a separate direct calculation on every selected history. If rounding can hide an interchange, report the guaranteed range.

## Observation before interpretation

This is a mechanism and interoperability check, registered after seeing overall translation, retention and earlier feedback scores. No labels or grades enter it. Authenticate both complete frozen generations, the terminal writer and all selected source pages. Use the full [translation](../translations/freeze.json) collection plus the questions, illustrated and transfer suites in [retention](../retention/freeze.json). Count availability by suite before evaluating the learned response. In source order take the first 64 replies per suite containing a lifted interval of 4 to 182 cells with two adjacent, unequal **interior feedback images** and a subsequent action. Take the earliest such interval and the earliest unequal adjacent pair. Use every eligible reply if fewer than 64. Keep the same page and complete previous events for all comparisons. Save counts of eligible source records, missing answers, tested widths, distinct pictures that map to the same view and any numerical exceptions.

For each selected history compare its prefix through this lift with two changes. First transpose that pair. Then separately reverse the complete interior. Retain identical reversals and report them separately. Recompute each prefix using the original and tilted averages. Compare the actual feedback, decoder state, total variation in the five event probabilities, chosen event type, copied endpoints and chosen drawing pixels when applicable. Report differences between the two averages on the untouched history as well. Reuse no hidden state across comparisons. Report preprocessing and inference time separately. Never interpret a change of probability alone as correct reasoning.

On the first selected example of each suite re-enter through the public API. Compare the next decision with the measured view and the following physical suffix across cached and recomputed paths. Continue up to 24 decisions or the remaining model capacity if less. Include new lifts, positions, stops and emitted pixels in the comparison. Exercise the always-short path and controls with fixtures even when the real data lack one of them.

Expose tilted feedback only as a separate research option. A usable implementation requires the uniform-view invariances, all numerical checks, distinct tilted views on every selected adjacent interchange, and at least one change in the decoder's event probabilities. Report any different decisions on recomputation. The original writer remains the default. No language score transfers to a changed answer.

Run one core with no accelerator, at most 8 GiB of host memory, no swap and at most 90 minutes. Keep source and answer pixels private. Publish only input addresses, numbers and hashes.
