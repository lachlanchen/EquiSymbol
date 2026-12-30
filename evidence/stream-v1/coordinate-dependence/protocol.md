# Isolating the cost of independence between two glyph coordinates

[Pair and Table](../paired-type/) differed in both their parameters and what they learned. Pair reduced camera parameters by 43.33%. Its small changes in question accuracy do not identify the cost of forcing the two coordinates to be independent. The following diagnosis uses the complete trained Table and no parameter updates. It measures neither the speed of Pair nor what an independently trained camera will learn.

## Intervention

Use all 768 extra strips of the original [restoration](../paired-type/restore.json), without the 96 training probes. Preserve the original order, group labels and repeated positions. Compare with both stored paths before scoring. Restore the Table model, run the same frame estimator and compare each original winning address with the earlier restoration. Report all differences. Within the conditional grid replace the joint probability table by the product of **its own** marginals, leaving the gate, blank and other addresses fixed. Keep row-major ties. Derive both probability laws from the same stored-precision model scores normalized in binary64. No text or targets enter this transformation.

Assess the 192 ordinary lines with earlier faces and the 192 in the unfamiliar face separately. Report the two corresponding shuffled groups and pooled counts. Count frame and whole transcript changes, exact lines, gains and losses, edit counts and mean negative log probability of the entire reference line in bits, including all valid CTC alignments. Include the original trained Pair in the greedy comparison on these same strips. Compare CTC against an independent direct recurrence for both laws. Report the maximum disagreement. No selection of a preferred camera follows. These are reused optical checks.

## Certificate

For each frame let $L$ denote the sum of absolute differences between the two **unconditional** grids, including the gate probability. Keep any earlier address outside the grid if its probability bounds the entire gate. Otherwise certify a unique best address by requiring it to beat every potential competitor that can change the decision, using the following tolerances on its original probability margin.

1. As a control use $L$ between two grid entries and $L/2$ between a grid and an outside entry. No threshold is needed against a rival if both addresses lie outside the grid.
2. Using both conserved marginals, require $L/4$ for one grid entry against an unchanged address, $L/2$ for grid entries sharing a row or column, and $L/3$ for entries sharing neither.
3. Retain strict inequalities with an additional $10^{-10}$ numerical cushion. Check row, column and gate conservation within $10^{-12}$, verify every qualifying winner directly and require zero false certificates. Count certified frames and entire lines, gains over the control and uncovered changes. This is a post hoc bound. The proof uses exact real sums, while the numerical comparison describes this implementation.

A new line certificate requires an increase in the number of fully certified lines with no false certificate. A smaller count or ties leave the bound as a mathematical observation. Independently evaluate extremal two- and three-row examples. Do not infer that the intervention actually saves model memory, corrects errors or certifies a source spelling.

Use one 4090 D with at most 23 GiB allocated, one CPU, 20 GiB of host memory and zero swap. Up to 90 minutes and 1 GiB additional storage. Keep the images, transcripts, paths and weights private. Publish code, formal results, aggregate counts and hashes.
