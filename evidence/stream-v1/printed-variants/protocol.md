# Which readings differ only in how they were written?

[Exact comparison](../checked-answers/) · [Frozen photographs](../ink-prediction/) · [Main reader](../shared-reader/)

Strict agreement across the question in type and the question in print accepted 1,274 of 5,000 answers. A view can change the reader's spelling conventions. How many of the 3,726 referrals are explained by changes in typography alone? Can a single reader checked twice make more useful decisions than three readers checked twice?

This is an exploratory analysis on a sample whose aggregate results are known. Fix the following before seeing differences under the new matching rules. Preserve all earlier scores. Use one CPU, 5 GiB RAM, no swap, no GPU, up to 45 minutes and no new model calls. Use the same 5,000 questions, scoring and source grouping. Keep raw answers and per-question contrasts private.

## One relaxation at a time

Within each view require a two-of-three majority, and require agreement between views. Compare in order

1. identical displayed marks and text, reproducing the earlier result
2. identical text
3. Unicode canonical composition (NFC)
4. removal of surrounding whitespace
5. replacing each internal run of whitespace by one space
6. mapping ASCII capitals to the corresponding lower case.

Treat blank, missing and unfinished responses as missing in all cases. Relaxations accumulate. Neither punctuation nor digits are deleted. They do not make equivalent classes interchangeable in general. In particular, product identifiers, scientific units and names can depend on case. Compare coverage, credit, the fraction with no credit, and conflicts of reference credit within an accepted class. A difference can remain after all relaxations.

Preserve the first decision when successive levels agree on the class. In a newly shared class use a member of the winning class in type, preferring Original, Ink then Answer. Always issue the entire original visible stream of one reader. The comparison key can never become a reply. Publish the incremental counts and score of each stratum. Check every preceding decision remains unchanged. An independent implementation will aggregate the votes using sets of positions and integer scores.

## Reducing the number of reads

One setting can also return a reply independently in print and in type. Test **Original twice** as the primary low-cost alternative, with the last comparison key and the unaltered typed reply. Test the same rule for Ink and for each remaining update. Compare also Ink in print with Original in type. Count calls and action decisions from the actual records. Compare against six calls, the earlier short circuit and Original in type. This cannot establish interactive time or energy.

For each two-read rule compare value against the exact crossed rule, all six calls with the relaxed rule and Original typed alone. Keep the earlier value $5s-4$ for issuing an answer earning credit $s$ and zero for referral, and report equal error cost separately. Compute 10,000 paired percentile intervals by resampling original photographs (PCG64, seed 1200433). Retain the earlier quality requirements for Original twice, namely at least 50% issued, upper 95% limit on zero credit under 5%, and a strictly positive lower limit for value versus all three controls. On success offer an optional mode for everyday short answers where letter case and layout may be ignored, showing both originals. Otherwise use the analysis to explain disagreement and keep these relaxations out of the automatic decision. In neither case claim independent confirmation or general correctness.
