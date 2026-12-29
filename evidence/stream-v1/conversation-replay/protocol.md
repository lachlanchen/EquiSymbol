# Can a shared GPU workspace shorten a real visual conversation?

The current [reading room](../reading-conversation/) reuses a photographed page between questions. During one reply, ordinary inference still appends the complete dynamic key and value matrices in every layer for every next symbol. The smaller [continuous reader](../continuous-ink/) held new keys in their final place. Test that idea on the full, untied 8B writer, with the page, question, reply and all earlier answers pictured exactly as in the application.

## One change to serving

Keep the original weights and gate. Every new prompt including all visual positions uses the stock prefill. For the subsequent single-symbol steps, fill an allocated tail by index. Run one captured graph per step, selecting an allocation rounded up to a multiple of 128 positions. Keep the actual attended length on device. Use the three actual rotary coordinates. Preserve the separate output projection, visual interpreter, feedback, stopping, page and branch checks. Materialize only the new suffix back into the turn's private history. A new turn may overwrite all workspace cells, even following an interruption.

No simultaneous users of one workspace. Test poisoned unused cells, reuse across the 128 boundary, invalid continuation and an interrupted turn. Compare actual full key and value tensors against ordinary inference on the first intact photographed four-turn story in each domain. On a mismatch preserve the evidence, stop eligibility and keep the ordinary method.

## Fixed application measurement

Use the [same 100 stories](../picture-conversation/requests.json) and the ordinary result frozen by the reading room on four photographed questions per story, first page only, 64 decisions maximum. This is execution parity on reused material. Do not open answer labels. Compare every submitted turn, gap, output byte, boundary, glyph, feedback value, displayed text, stop, earlier position count, live branch length and shared memory report to the existing intact branch. Include the first four stories in each of the five domains in a balanced clock comparison. On those 20 stories reset fully between methods and time the two routes twice in ABBA order per story, starting with ordinary on even story ordinals and replay on odd. Warm both methods on the first story. Use synchronized end-to-end times from the same original image bytes through the complete response packets. Exclude loading, compilation and independent verification, report these separately. Account for resident replay memory during both steady clocks and measure its increment. Report seconds, number of decisions, peak allocated bytes and whole-board energy if available. On the two [English and Chinese note pairs](../../../research/reading_conversation/notes.py), compare the ordinary and captured outputs for typed text and the original anonymous glyph packets through the same public conversation class, with the normal 192-decision budget.

Require full parity and a positive lower 95% paired percentile limit for time saved, using 10,000 whole-story resamples within domain (PCG64 seed 512296). Report the ratio of summed mean times, the one-time compilation cost and its break-even at this mix of story lengths. Only then offer opt-in replay for this configuration. Preserve the ordinary option. No accuracy, cost or speed extrapolation to other devices or to page selection.

Use the shared local model on one RTX 4090 D, one host core, at most 20 GiB of host memory, no process swap, two hours for replay and one for checking. Keep source images, tokens and answer texts private. Publish hashes, counts, environmental measurements and numeric comparisons.

## Implementation before the timing run

The project also has a [shared writer for the older 8B desk](../shared-writing/). Reuse its captured operations, which already include the untied projection and reduction over legal symbols. The new comparison tests that implementation with this application's full-resolution notebook, private prefixes, reordering, rollback and live closure of each answer packet. Credit the earlier kernel separately.
