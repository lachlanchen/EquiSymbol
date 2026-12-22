# Learning which pieces of a photograph are acceptable answers

[Photographs and evaluation](../bilingual-evidence/edition.md) · [Trained visual field](../conditional-ink/) · [Decision from a distribution](../surface-decision/protocol.md)

## Question

The existing reader learns a density around the centre of the answer, then returns the rectangle attached to one site. On the [earlier English reading task](../glyph-reentry/), two dozen correct spellings with an adequate candidate still led to the wrong region. Several sites may show the right word. Some words have no admissible crop at all. Even perfect prediction of a distribution over sites need not put the highest logit on an acceptable answer. Can direct supervision of visual success improve the physical return? Can an absolute reference for that success give a rational decision to decline?

This comparison is fixed after the original question network has been trained and **before** producing any of its held readings or grades on EST-VQA. Learn from the same training images and the true annotated quadrilaterals. At test time keep that network, its question, the photographed page and all candidate regions fixed. Read neither a written reply nor a transcript. This reader runs without an 8B model or external OCR.

## Intervention and controls

For each visual action record one bit of supervision, whether its overlap with the original polygon meets the released criterion. A decline always receives half a point. At training give the decline logit zero and weight one half. Give each successful action weight one, all others zero. Use cross-entropy on the **sum** of these weighted terms. The last layer should learn the ratio of success to decline value. This is a variant of [pick-all-labels training](https://proceedings.neurips.cc/paper/2019/file/da647c549dde572c2c5edc4f5bef039c-Paper.pdf) with a [reference label](https://ke-tud.github.io/~juffi/publications/ecai-06.pdf). The reference remains present even when every action fails.

Train two otherwise identical controls. Divide the entire loss by the total target weight within each question in one. Use a sum of ordinary binary cross-entropies over all actions, with no competition, in the other. All three use the same initial weights, orders, optimiser and number of steps. Keep the previously trained spatial classifier and all 16,080,202 of its parameters frozen. Use all 19,362 training cases of the released course including empty hit sets. Register the exact model and derivation before fitting. Compare only final weights.

## Evaluation before any adoption

Use the full 4,525 questions on 4,000 decoded source images in both languages of the [original comparison](../bilingual-evidence/protocol.md). Retain any illegible questions. Use every eligible site of the same 80 by 80 grid. Archive all five decisions at once, including the peak of the original question field and the [physical risk minimum](../surface-decision/). Evaluate the new method also on the existing exchanged questions. Seal every issued reply, offer, score and decision before opening test references for any of the related comparisons. No other test variants or fitted thresholds.

Use two primary endpoints.

* **Forced**. Return the best region in original coordinates. Require its intersection with the annotated polygon to cover at least half the convex hull of their union.
* **Optional**. Return only if the forecast of success is strictly above one half. Use one point for a correct return, minus one for a false return and zero for declining. This is an affine transform of hit credit with half a point for declining. The forecast is the reference value times the exponentiated logit, clipped to one, on both competitive methods. Use the sigmoid on the binary method. On the two existing rules use respectively the top site's mass and the best coverage mass under the same 48-bit truncation.

Give the full confusion counts and coverage, the mean squared error of the issued probability against the forced result, and the best hit rate available among the proposals. Also show performance on queries with no available hit. No transcription credit. Verify physical choices and output pixels on every case. Replay original coordinates with a separate implementation, including threshold ties. Give gains, losses and paired intervals for all main contrasts. Draw 10,000 samples of decoded photo identities with replacement, taking all their questions together. Use PCG64 seeds 1200468 overall, 1200469 for English, 1200470 for Chinese. Report marginal 95% percentile intervals. Compare raw averages over questions. The earlier end-to-end 8B reader serves as a separate scale comparison, with its existing **physical** hit rates.

Require a positive lower endpoint against both existing physical decisions and the exchanged question in each language to recommend the new forced policy. Require the same comparisons on optional value as well as a positive lower endpoint against always forcing its own answer and always declining for recommending the optional policy. Require improvements on a given measure against both matched trained controls, separately in each language, to credit this loss on that measure. To claim a competitive compact result require at least 100 times fewer deployed network parameters than the full writer and a two-sided lower limit above −3 percentage points in each language against its original frozen combined **location**. Record the complete comparison regardless. Keep the existing model on failure. Do not transfer a successful location claim to translation, independent generation or explanation.

## Resources

Use the same 4090 D for extraction and training with up to 94% of the allocator, one CPU core, 20 GiB RAM, no swap. One hour per GPU stage. One core and 12 GiB or less, no swap and two hours per CPU stage. No concurrent training or generation. Report measured incremental and inherited costs separately. Retain private case material locally and publish aggregate results, executable code and weights. Include a standalone original-pixel interface and compare its CPU decisions to the sealed answers.
