# Reading a short question through a wider alphabet

The [input audit](../direct-questions/observe.json) found 411 missing marks across 208 of the 256 typed Taiwanese Chinese questions and 369 across 191 pictures. That comparison used the original reader's 8,286 shapes. The [full script](../full-script/) alphabet already carries 1,834 more forms and 2,106 more actions with unchanged existing rows. Can this difference in visual vocabulary change the answers to questions with no source passage?

This is a secondary experiment on the same 256 [MKQA](https://aclanthology.org/2021.tacl-1.82/) groups in three languages and two forms. The protocol follows the input census and precedes any evaluation of the short-answer fit. Keep the [original comparison](../direct-questions/protocol.md) and all its decisions intact. Use every recorded typed and photographed input, including failures. Give every method the same order, grouping, instruction, greedy decoder, limits and final learned short-answer update. No new weights, language tags, sample selection or camera reruns. Measure the entire procedure on one RTX 4090 D, at most 20 GiB allocated, one host core and 14 GiB host memory, zero swap, 120 minutes per phase, up to 2 GiB of additional files with 48 GiB free.

## Two independent switches

1. Original input and output. Reproduce the recorded trained model in a fresh process under the same batch schedule. Identify and disclose any differing answers. Compare every surface, end decision and recorded action sequence.
2. Wider input only. Embed the additional runs by the [existing rule](../full-script/geometry.md), while retaining the old head and possible feedback. Input-only control rows keep their inherited values.
3. Wider output only. Keep the earlier input runs, accounting for the shifted prompt rows. Add the extra writing choices, including their input feedback after output. This condition may use extra spellings, but cannot read more of the question.
4. Wider input and output. Restore the same expansion on both sides. No adaptation to the extra rows.

For each application of the input switch assert every old mark survived in order and dot by dot. Measure how many fields and characters become known, how many previously unreadable names the reader can now use and how often an answer contains a new shape. Check the emitted packet against every group of decisions, the transcript and the physical feedback used for the next step. Keep the trial entries in a private archive. Close all four outputs before any new scoring. A separate report contains aggregate counts and hashes only. Do not use any MKQA question or answer to train or calibrate.

## Decision

Use the same alias rule, stop requirement, group weighting and zero credit for failure as the original study. State exact numerator, F1 and stopping per language and input form. Report how many references can be fully spelled under each inventory. Include the 208 and 191 input gaps as preidentified breakdowns. For each view on the 256 Taiwanese items, compare Both with Original, Input with Original and Both with Input. Also report Both versus Output, Output versus Original and the interaction (Both minus Input minus Output plus Original). Keep 10,000 paired question-group draws, PCG64 seed 30270603, and percentile 95% intervals. Recount individual paired outcomes and intervals. Any repeated source remains paired with itself.

Claim improved answering through inventory expansion only if both primary lower bounds for Both versus Original on Taiwanese Chinese exceed zero, with no loss of more than five percentage points on either other language under either view. Additional known symbols alone cannot establish a knowledge gain. Even a positive comparison is a repeated-panel study. Leave the general release unchanged pending an independent test on new questions.
