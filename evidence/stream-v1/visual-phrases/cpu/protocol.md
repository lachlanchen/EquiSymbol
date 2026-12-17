# Faster CPU reading of uncut input

A trial on one authored English fixture spent 19.4 of 27.2 seconds in the CPU alphabet calculation. The camera computes the posterior mean of an embedding and then discards it. Bound uses a different value at this point, the direct embedding indexed by the winning class. The optical question correspondence still needs the exact normalizer.

## Intervention and decision

Remove the value product and its weighted vector sum from the CPU image reader. Keep the original detector, posterior maximum and normalizer, table, confidence threshold, running scale corrections, gap decisions and question access. Use the same 1,024-class slabs, floating-point dtypes and original page chunking. Typed or presegmented glyph inputs retain their existing path. This change applies to the stage at which Bound opens a page. Other readers that use the mean may still require it.

Run on a single pinned CPU core with no GPU, no swap, at most 5 GiB and 90 minutes. Use the first original development article of each of the four collections in the [Bound study](../), both printings, and the two uncued questions. Include the first English news article repeated four times as a constructed long input, with the two existing typefaces and the first original question. It tests the long input path only. Retain each of the eight original printings even on disagreement. Authenticate the development images against their original hashes before timing. No new answer labels.

Warm both routes on the same separate, authored training-independent fixture, then alternate the ordering in three traversals. Measure opening and answering separately. Verify each predicted slot, its confidence bits, the positions, proposed forms and original pixels against an ordinary opening. On the short pages also check the saved query keys, log normalizers and direct embeddings. Compare answer rectangles, evidence and answer pixels, spellings and probabilities exactly, including both questions and erased controls on the development documents. On the long pages use Raw solely to check the physical implementation. This does not decide which long rule to use.

Adopt for the Bound CPU reading interface only after exact original and answer parity, and strictly shorter median total opening time on both the unmodified and constructed groups. Report absolute times per printing, the end-to-end change including answers, and fixed loading and warm-up costs. No change to model size or evidence of new language ability follows from this comparison.
