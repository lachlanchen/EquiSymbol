# When does a pictured request require a general language model?

[Photographed subjects and signed directions](../visible-subject/protocol.md) · [Caption model](../illustrated-order/protocol.md) · [Original Wikimedia material](../ancient/chronicle/reader/)

A reader restricted to illustrated entries returned another character's history for a missing subject. Its successor predicts the subject before opening the book. This exposes a possible saving. When a confident point already selects an absent subject, a decision on the order of the forms cannot change the pictures. On the remaining requests it may still be essential. We will compare two distinct ways of using fewer resources. This plan precedes the new subject fit and any output from it.

## Common experiment

Use every original request and the same edition, subject network, fixed optical acceptance rule, pictured captions and reconstructed full resolution question as in the [subject comparison](../visible-subject/protocol.md). Do no further learning. Use the same frozen anchors. Preserve raw results and their page and packet digests before joining the current answers to the references. Do not inspect the signed subject experiment's grades before the additional predictions close. Do not move a threshold, replace a heading or select cases based on a model output.

* **Joint** is the previously specified general control, with its full direction computation and its fallback spelling search when optical reading fails. Its real release archive is the control for all rows. Reissue an independent end-to-end public call on the first 128 questions in the anonymous source order, including all optical, glyph and book steps.
* **Deferred** first attempts optical reading. If it recovers an accepted heading and the local edition cannot produce a table under that heading, issue the identical stop, status and heading, with no direction, without calling the general model. Otherwise complete the full path. Verify every terminal decision against Joint. The visible result includes the original answer stream, heading and status. Diagnostics may differ. This saves calls and retains the general model in memory.
* **Local** uses the very same subject pointer. Decline a lost subject, without a fallback. On a table, use the [existing learned direction model](../illustrated-order/fit.json) from the earlier full image experiment. Compare forward and reverse probabilities under the explicit historical task. Always compute the direction from the whole picture. Use the same learned caption model as Joint and the same physical feedback. No language model or transcription is needed for this process. Record its cost in a distinct cold CPU process and commit all results before either comparison is scored.

For the matched timing sample alternate the two general paths by source ordinal, using one loaded model. Include the original question bytes, visual reading, any early exit, heading transmission, opening and full glyph feedback up to a returned response. Charge the same image ingestion path to Local. Serialize archives separately. Measure one core, synchronised GPU time where applicable and main memory. Count the parameters and bytes of all participating networks, templates and other assets separately. Report the head and caption networks even if no entry is opened. A ratio of loaded learned weights is neither a time ratio nor a total system compression ratio. The previous direction reader was trained on this task. Report overlaps in training materials when addresses permit. We do not claim equal training effort.

## Primary measures and consequences

Report results separately for available and missing subjects, by language and overall. Require correct heading, complete drawings, their requested order and stop on the available half. On missing subjects require a named decline under the exact heading. Report false illustrations too. A perfect pair meets all eight requirements. Keep each comparison paired. For paired uncertainty resample complete subject pairs with replacement, PCG64 seed 1200423, 10,000 draws, linear percentile endpoints at 2.5% and 97.5%. For time pair the same calls and use the ratio of sums over drawn pairs represented in the timing sample. Give the actual composition and subject count. Identify any incomplete pairs in timing.

Require zero changed visible answers and at least one saved call for the exact early exit. Require a lower time ratio above one for a speed claim. Local qualifies as a compact replacement **on this task** only with all of the following.

* The Joint quality minima of 75% available accuracy and 75% named declines are both met by Local, with no more than 5% false illustrations.
* The lower limit on Local minus Joint is greater than −0.02 on complete available answers and on named declines.
* The complete learned model uses less than one hundredth as many parameters. Report any loss in perfect pairs or in either language. Speed is separate.

If any condition fails, leave the small path experimental. Count and preserve wrong and partial outcomes. Spellings, labels, order, detection and meaning are different tasks. This comparison cannot establish an efficiency claim for open questions.

## Working editions

Exercise the original two pictured questions for 水 and 日 in both directions using text, tokens, direct glyphs and a second photographed request. Compare the local fit edition, the wider private collection and a separate portable public edition using the existing [Commons](../ancient/chronicle/sources.md) plates. Check the actual returned crops, order and source links. Use a real local browser with one worker. These repeatedly studied examples do not enter the primary numbers. Keep all private sources, replies and pictures local. The public atlas drawings are individually credited and may be shown.

Use one 24 GB 4090 D with a 94% allocator limit and one CPU, up to one hour with 20 GiB host memory per general model or browser run. Use one CPU and 8 GiB for up to one hour per other phase. No swap. One heavy job at a time.
