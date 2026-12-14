# A decoder that can lift a strip of a page

The [census](index.json) recovered 8,279,524 training pairs. Earlier question readers can return an exact rectangle, but do not decide how to continue after it. Repeating the address decision for every cell of a long quotation gives multiple opportunities to drop, reorder or repeat marks. This trial lets one selection take a contiguous strip. Keep the drawing action to express text absent from the source. The order of the actions and the stop are learned.

## Selecting actions for training

Use all sources in the previous [admission rule](corpus.md). At the next unconsumed target glyph, match the longest exact prefix against **all** earlier visible fields in the prompt. The earlier source address wins ties. Stop a match at a structural event on either side. Lift it as a single strip if it is a whole answer or a whole request field, has at least four glyphs, has two or more with a non-ASCII glyph, or begins with a glyph outside the ten-face training alphabet. Otherwise train a single drawing. Advance by the number of emitted glyphs. A lookup marker, field break and end of reply are individual structural actions.

This deterministic left-to-right alignment is a teacher. It has access to both sides only during preparation and training. It neither runs at inference nor gives the shortest possible program in general. Scrambled questions and source images can still fool the learned pointer. Count lifted positions and drawn positions separately. A lift has to name an actual source interval and return its original pixels. A drawing has to cross an eight-bit grayscale boundary before it can receive a character code. At generation the recurrence can see the emitted images and their boundaries. It has no access to their readings.

## Checks before training

Use the signed row index and authenticated local source files. Maintain a separate table for the additional 378 visuals from training and verify the old keys. Check every action against the original ranges and re-expand to recover the original response. Independently align examples spanning collections, lengths, earlier questions, internal development and retained requests. Count one-step nonempty answers and opportunities to lift characters outside the frequent alphabet. Report storage and visual presentation fallbacks separately. Record the cost of direct random access to real paired batches. Count complete source, target and action lengths to set batch sizes before timing the model. Keep long examples in the audit even where capacity excludes optimization. The full teacher is compiled on demand. Do not store another copy of the dialogue.

Use one CPU with at most 5 GiB host memory, no swap and 90 minutes. No fitted decoder or external assessments in this step. Require exact reference reconstruction, independent agreement, reproducible archive access and complete picture measurements to proceed. Preserve any failed checks and diagnose them before fitting.
