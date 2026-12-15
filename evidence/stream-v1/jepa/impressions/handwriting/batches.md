# A batch-size effect in the frozen visual control

The first Qwen3-VL optical comparison stopped before producing a handwriting ledger. The centered vector at a printed address had to agree across two packings of the same reference to within 0.005 per coordinate. The [original code](https://github.com/lachlanchen/EquiSymbol/blob/d1899da24830f4463133cbf8fa9bb1e5f9b0dcd8/research/emit_ilm_hands.py) failed this check. Its failed process took 46.676 seconds, with 5.2 GiB peak host memory and zero swap. Log SHA-256 `6e024b4f5655b29af99e1fc97e0fc5284906ca6f5bb5adfb8a0179d1f056950a`.

The [print-only check](batches.json) compared all 20,975 canonical addresses in the two packings. Batches held 256 pictures except for the last 239 and 201 respectively. After centering, eleven vectors differed by at least 0.005 in one coordinate, with maximum change 0.00695. All eleven belonged to the last batch of the single-reference packing. The maximum earlier change outside both tails was 0.00000236. The means were computed anew in each pass.

We extended each short batch to the full width and then discarded the extra outputs. Varying the padding from zero to full intensity, substituting other reference pictures, or moving the batch elements cyclically produced no change to any genuine vector at fixed width. With equal width all 20,975 normalized vectors and their common centering vectors agreed exactly across the two banks.

Before the first joint answer comparison we changed only the archival optical path to use that fixed width, including the final observation batch. The original one-at-a-time calls and all timed batches retain their specified sizes. There is no cross-image attention. The new reference check requires exact equality. All four completed control runs retain their original program digest `1f128d597b318a785ef6c11655e74af080901473411967537c649a3091c17989`. The [combination check](../../../../../research/compare_ilm_hands.py) requires the specific version appropriate to each record. The failed and diagnostic costs are additional to the prospective timing comparison.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
