# A language teacher for a reader that runs on ink alone

The small [visual predictor](../README.md) responds to its question. Its [remaining errors](../questions/) include 113 complete misses in 177 attempts on Chinese place questions. In a separate mixed-print panel 827 of 975 Chinese article–run pairs miss *both* answers. Those panels have been evaluated before. This experiment measures a change on those benchmarks. It cannot certify generalization to untouched articles.

## Intervention

Use the local frozen [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) as a teacher on the **training partition only**. Give it a Chinese question followed by a passage. Repeat with an equal number of innocuous identical question tokens. Keep the same passage token IDs at the same causal positions. No answer labels, proposed answers, decoding, OCR, instruction tuning or model selection enter this step. The teacher is a pretrained language model. Its original pretraining overlap with public data is unknown.

Subtract the two states after the 14th transformer block, indexed from one. Center that effect over each passage to suppress a question-only offset, using the actual correspondence to printed characters. Compress from 1,024 channels to 64 with a fixed signed orthogonal projection and unit-normalize each nonzero vector. Map subtokens to the exact original scalar spans returned by the fast tokenizer. Average all states covering each scalar before centering. Blank the auxiliary target at uncovered positions and report them. Neither padding nor prompt cells are scored. Each original question and passage is analyzed once. Both historical prints on the paired course receive the same targets at the original physical positions. Keep full answer labels separate from the teacher path.

All runs start from the same 381,666-parameter Shift reader and use the [same SQuAD, CMRC and DRCD training course](../../page-encoder/glance/parallel/), including both Chinese page impressions and the full span objective with paired agreement. Retain 14,830 updates per run with seeds 604107, 604108 and 604109, AdamW settings, dropout, step schedule and no checkpoint selection. The Chinese batches alone add a 16,704-parameter two-layer training head. Compare four fits.

* **Hidden** predicts these targets on sampled eight-cell missing regions. The earlier [mask rule](../protocol.md) also removes the indirect copy channels. This is a JEPA-style conditional prediction objective.
* **Moved** uses the identical scheme but rotates the target sequence by half the passage. It preserves the page and global target distribution and breaks local correspondence on passages of length at least two.
* **Detached** measures the same prediction with gradients blocked at the student state. The head can learn, but its gradients cannot change the reader.
* **Visible** has access to the complete ordinary reader state at the same sampled sites. This tests whether covering the target marks actually helps.

Apply the same cosine loss with coefficient two as in the earlier study. Use per-batch normalization over supervised auxiliary sites with a zero contribution if there are none. A target with zero norm is not supervised. No text ID, language state, fitted head or teacher file should be needed to read after training. This tests one form of language supervision. A good result by itself would not isolate linguistic knowledge from other localized features in the target.

## Decisions

Use the full fixed panel of 6,752 requests per model, including the 1,203 original single-question MLQA pages, the 1,026 mixed-print questions, question erasure, the changed-print and character forms panels, and the established screened DRCD **development** subsets. Do not access the DRCD official test. Freeze outputs across all seeds before joining them to the existing scores and labels. Preserve pictures and exact start and stop addresses privately. Count any invalid selection as incorrect. Use a paired 10,000-draw percentile interval, resampling whole articles while keeping seeds, views and questions together, with PCG64 seed 604211. Retain separate per-seed counts, single-answer exact, repeated answers, and both-exact per two-question article. Report response time and the full training cost, including teacher preparation.

For a primary win require Hidden to exceed Detached **and** Moved on the single-question Chinese and mixed-print Chinese MLQA panels with all four lower 95% limits above zero. The lower bound for the single-question English, mixed-print English and original DRCD development panels versus Detached must exceed −3 percentage points, and for Chinese mixed-print both-exact it must exceed −1 point. Intact Hidden must beat erasure on both Chinese MLQA panels. An advantage specific to hiding also requires beating Visible with positive lower bounds on both Chinese panels. Preserve the current default in case of failure. Even a pass merits a fresh external comparison before any switch. Other strata, including the earlier word patterns, are descriptive.

Prepare inputs on one CPU with at most 5 GiB and no swap. One GPU job at a time. A single frozen teacher pass or a job with at most two independent training ranks has at most 18 GiB VRAM and two CPU threads per GPU, 20 GiB total host memory, zero swap, three hours per phase. Record inputs and code digests before production use. Preserve all terminal fits. No second attempt for model selection.

## Relation to prior work

[I-JEPA](https://arxiv.org/abs/2301.08243) predicts representations of missing visual regions. [VL-JEPA](https://arxiv.org/abs/2512.10942) learns to predict target text representations. Here the target is a **spatial distribution of changes** induced by the question on a fixed printed source. The original glyphs remain available to the answer mechanism even if a mark has no dictionary entry. The answer is an extract from that page.
