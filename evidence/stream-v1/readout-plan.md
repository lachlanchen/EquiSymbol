# Reading small print after locating the word

Even with the supplied word boxes on the 149 development forms, the [original transducer](forms/words.json) recovered 12,293 of 22,090 normalized words. A printable Latin restriction raised the count to 12,815. The full-page [ruled path](forms/README.md) locates many of the misses, so a better transcriber could help even without further layout changes.

## Question and intervention

Can a small contextual classifier on the *same frozen convolutional features* recover more of the type on these sheets? Use the selected [sampling density](form-detail-plan.md) without further changes. Learn one bidirectional recurrent layer with a CTC readout for printable ASCII and a rejection class. Include a learned script probability. A rejected line keeps the existing multilingual scores. Preserve the other paths for short inputs, rotated columns, detailed books and pictures of historical signs. This is a visual sequence learner. It has no lexicon, supplied field names or source boxes at inference.

Use just the [119 fitting pages](forms/internal.json) for supervised form training. Take the actual word crops and strings of adjacent words on a common baseline. Mix them with reduced-resolution observations from the [printed training corpus](type-data.json) to teach rejection of other scripts and to reduce dependence on the form vocabulary. Use CTC only on physically feasible targets. Keep checkpoints and source values private. Count the entire additional classifier, both directions, the script decision and running costs.

## Decision

Use a single terminal fit with at most 250,000 new trainable parameters, 12 passes over a frozen feature table, AdamW and a cosine schedule. Compare against the selected layout on all 30 internal validation pages. Require a positive lower 95% paired limit for the page mean F1 gain, increased spatial recall, a median below 3.5 seconds and no loss in any prior line or book group. Keep the incumbent otherwise. Report the development outcome separately from the unexamined 50-page [test](forms-plan.md). Record any internal use for later improvement. The form-specific calibration is bounded to one low-priority CPU core, 4 GiB memory with no swap, 60 minutes per stage. No new GPU work.
