# What counts as a better visual writer?

The [continuations](design.md) hold 54,489,798 learned parameters outside the paint module common in architecture and initialization. All are trainable. The primary question concerns **Shared**, which has the fewest parameters. Dense tests the price of sharing. Repeat estimates the effect of more training with the original readout. A clean claim about tying alone would require holding the hierarchical factorization fixed as well.

## Free translation

Use all [1,024 additional pairs](translations.json) in both directions. Collect the original writer with Address feedback, Repeat with the same feedback, Dense, Shared and the [separate native text assistant](../feedback/external/). The last system is a reference point with a different architecture, interface and training history. These requests measure free generation, without a passage containing the answer or a retrieval call. Preserve the order in the source projection, the original greedy procedures, the limit of 192 decisions including the stop, and all overflows. Require the output of every arm to be complete and bound by an external digest before joining any translation references.

For each visual reply save the physical actions and ink. Validate serialization against the actual source. Use the frozen interpreter and the original sentence [chrF2 implementation](../../../../../research/grade_stream_replies.py). Count a missing, capped, control or invalid reply as zero. Preserve exact matches and termination separately. Also read drawn cells with a literal inverse of each pen's available picture bank. Require exact membership of all generated cells, leave an ambiguous inverse unresolved and report this separately from the common learned interpreter. Preserve lifted pictures and their original readings. Flag a physical loop if the last three consecutive runs of at least four cells are identical for some period from 4 to 32. Include validly stopped repeats in that diagnostic. No repair of any reply.

Give equal weight to each corpus and direction. The macro statistic averages the two directional scores on each pair, then the pair means within each corpus and finally the two corpus means. Resample pairs within corpus, keeping both languages and all conditions together. Draw 10,000 times using NumPy PCG64(8125902), OPUS first, then FLORES. Report two-sided percentile intervals at 95%, in units of 0 to 1. In each group compare with the next reference cyclically in that group's original order. These tests use sentence similarity and cannot replace judgments of semantic accuracy or entailment.

Require the following together for the primary quality claim.

- The lower endpoint of Shared minus Repeat and Shared minus Address exceeds zero on the macro score. The lower endpoint of Shared minus Dense exceeds −0.02.
- In each of the four groups Shared ends validly on at least 90% and loses at most 0.02 in the mean against both visual controls. Its lower endpoint against mismatched references must exceed zero in all four groups.
- A claim of parity with the text assistant requires a lower endpoint above −0.02 against that assistant in **each** group as well. Neither test establishes general chat proficiency.

Report Dense against both controls with the same summaries, as a secondary comparison. If Shared fails and Dense improves, retain Dense as a research option and identify the cost. If neither improves, keep the original available and use the differences to choose a new experiment. No change of grouping or use of another checkpoint after seeing outputs.

## Preserving visual and general abilities

Replay all [15,280 registered inputs](../generation/sources.json) for each of the four visual systems under the [original generation rules](../free-generation.md). This includes elementary arithmetic, MGSM, XQuAD, MLQA, translations, separately supplied questions, the 1,024 illustrated cases in three layouts, a genuine autonomous lookup trial and the [2,160 requests with and without unfamiliar images](../transfer/protocol.md). These are reused diagnostic sets. Preserve the original reference-free, serialized outputs. Wait for all four releases before the new comparisons. Retain the original graders and natural stopping rules. The lookup condition permits only the writer's own literal request to the original training shelf.

For a broad replacement additionally require Shared to stay within two percentage points of Address on stopped exactness in each language on arithmetic, MGSM, XQuAD and intact single-message MLQA. Require the same margin on the illustrated compound score for each of the three supplied layouts and autonomous lookup, and on exact physical picture returns for intact questions under both assignments pooled in each language. Always report the exchanged or blank controls. Check public inference, input adapters, generated pixels and costs separately before any promotion. Preserve the existing writer for rollback.

## Cost and integrity

Run each generation condition serially with at most one RTX 4090 D, 19 GiB allocated device memory, 16 GiB host memory, two CPU cores, no swap and a 90 minute limit per condition and cohort. Permit separate CPU verification or scoring jobs of one core, 8 GiB, no swap and up to 90 minutes per condition and cohort. Preserve source messages, private replies and corpora in local storage. Publish addresses, hashes, aggregate counts, uncertainty and measurement details. Track actual parameters, extra models and picture bytes, process time, device allocation and board energy where available. A speed claim requires measured time for the same workload and an explicit account of quality.
