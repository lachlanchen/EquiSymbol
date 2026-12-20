# A word or a picture in the same reply

[Question and criteria](protocol.md) · [Source counts](requests.json) · [Physical training inputs](planes.json) · [Output law](../../../equisymbol/visual_dialogue/inline.py)

A reader might ask for the bone inscription, the pronunciation in type and the seal form, in that order. The page has numbered examples. An answer need not give their numbers. The writer must place the examples themselves around a legible transcription. This comparison tests whether conserving the mass of each printed digit and its pictured sibling improves that task. It measures exact quotation and spelling. The page supplies the evidence.

## Training

Start each run at the last update of the [same page reader](../visual-library/method.md). Its frozen base has 2,127,532,032 parameters. Train the inherited rank-32 branches in the last ten blocks, with 6,225,920 values, and one zero-initialized projection from 2,048 coordinates to one scalar, with bias. Keep the earlier update separately for title reading. Serving one condition adds both updates to the memory bill even though only one runs at a time. Keep the shelf, processor and glyph channel separate from parameter counts.

The 1,536 Chinese entries and 1,536 English entries contribute four pictured requests each. Both writers receive identical prompts, labels, trainable state and batch order. The 12,288 sequences have 13,824 picture decisions and 55,973 ordinary decisions including stops. During training, the causal input at a pictured reply position is the reserved embedding plus the embedding of the row number. At inference the reader recovers this address from the stroke and its boundary.

* Shuffle each of eight lists in input order with PCG64 seed 1200362. Use two examples from each combination of domain and request type per update. Sort within each update by decreasing length and pack into at most 4,096 padded input positions and 192 target decisions per microbatch.
* Minimize mean negative log probability over each complete response including stop, then average over all 16 examples. Train for one pass of 768 AdamW updates. Warm the inherited branch linearly to 0.00008 over 32 updates and decay by a cosine to 0.000008. Use double this rate for the scalar projection. Set the moment coefficients to 0.9 and 0.95 and weight decay to 0.01. Clip the joint gradient norm to one. Use a bfloat16 base and float32 trainable states, scores and optimizer moments.
* Before fitting, compare split and full transformer execution on the widest and densest microbatches before and after one discarded step. Verify exact restoration. Save recovery state every 128 updates. Evaluate only the terminal states.

## Free answers

On each of 768 pictured review requests the original trained reader spells a title without seeing the answer. It uses that spelling only if it ends naturally. Open the corresponding page even if wrong. Keep a failed opening as an error. Feed the same photographed request and actual page to each writer, then separately supply the intended page. Reuse a call only on identical rendered pages and identical ordered inventories. Read at most three questions together. Preserve lookup, preparation, writing and archiving times separately.

Take the most likely joint action at each step. On ties use the existing deterministic physical traversal. Never intervene during evaluation. Use a maximum of 96 decisions, including stop. Verify the two raw and reassembled EquiSymbol streams against each stored answer, reconstruct all feedback codes from the marks and verify the selected page rows. Check both full releases before reading the paired reference file. The reference ledger, material from the books and the raw model records stay local.

## Interpretation

A picture must match the original by its physical identity. A transcription must match every UTF-8 byte. Score order and channel jointly, including termination. Ordered text and picture subsequences are secondary diagnostics. The primary grouped measure, the paired intervals and the separate thresholds for choosing a default are [fixed in advance](protocol.md). Apply the control thresholds within each domain. Both English and Chinese readings of a mixed pair stay together during resampling. Compare the supplied page only as a diagnostic. No general chat or translation claim follows from this task.
