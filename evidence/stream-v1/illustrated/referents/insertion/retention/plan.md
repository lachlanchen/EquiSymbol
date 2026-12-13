# Can rehearsal preserve a visual reader's competing answers?

The [insertion trial](../) improved illustrated answers by 37 out of 512 relative to its parent. It also lost seven English word origins out of 128 and 21 selections of the later of two candidates. The former exceeded the registered limit. This follow-up changes only what the model learns from old examples.

## Intervention

Use the earlier **paired** starting point, [two complete insertion passes](../training.md), all 1,048,576 natural-order insertions and the exact old replay batches from [continued training](../../../../../../research/train_stream_insertion.py). Copy the seed, loss on new requests, old labels and role penalty, schedule, optimizer, gradient bounds and precision. On an old batch also ask the updated visual reader to reproduce the paired parent's full distribution over legal spans on that batch. Compute both softmax distributions at temperature 2. Add the mean forward divergence KL(parent || updated), multiplied by temperature squared and coefficient 1. All finite legal spans contribute, including competing subjects with the same pixels. No decoder or test input supplies a training target.

This use of a frozen teacher draws on [knowledge distillation](https://arxiv.org/abs/1503.02531) and [Learning without Forgetting](https://arxiv.org/abs/1606.09282). We have access to the actual earlier training questions. We compute teacher probabilities on replay, unlike the stored logits in [Dark Experience Replay](https://arxiv.org/abs/2004.07211). The comparison includes a simple additional baseline related to [weight averaging](https://arxiv.org/abs/2203.05482). Average the corresponding parent and continued parameters once with equal weights. Do not tune the mixture.

The candidate is the final update of this one new fit. Compare with spelling, the paired reader, the earlier ordinary continuation and the fixed parameter average. Each neural arm makes its own decisions with a single reader, no test-time teacher and no query-dependent routing. Use the original frozen writing model and pictures unchanged.

## Evaluation

Retain all 5,234 original selection questions and the 1,024 inserted-study questions as repeated diagnostic tests. Keep published earlier results. Verify identical model choices when the same computation is used. Add 32 new authored Chinese wordings, distinct from every previously reserved question, and apply each to 16 of the earlier 256 title families. Give each family two wordings by a fixed hashed order, seed namespace 841801. Repeat the same question with the two requested stages exchanged. Include brief colloquial and full requests. Some questions omit a request for a tone mark. Always require it in the illustrated score for comparability and disclose the mismatch. Keep the earlier compound endpoint, ordered original image digests, language, valid text, name and tone and measured end. Also measure cited, both-order and any missing entries separately. Free writing on new questions only. A correct image pair does not verify prose.

These questions measure wording transfer on previously studied pictures, not transfer to unfamiliar books. Membership in an earlier writer training partition stays visible. The training data are fixed. Seal the new question roster and code before running the new optimizer. No evaluation or demonstration subject can be added to supervised training. Reuse one physical reply when the complete request and consulted page are identical.

## Decision and limits

Primary contrast is illustrated success in the first requested order, new distillation minus spelling. Compare against paired, ordinary continuation and averaging as well. Use paired percentile intervals with 10,000 PCG64(841802) draws resampling whole families, then whole wordings separately. Names, tone and each illustration remain separate counters. No superiority claim unless both lower limits exceed zero.

Offer the distillation reader as a local option only if both contrasting lower limits against spelling are positive, the point estimate also exceeds paired, and the earlier retention limits are met. Retain the [earlier decision](../plan.md) on the previous readers. For the new reader, additionally require at most three percentage points lost from paired on later competing subjects and four-way replacement in each language. An ordinary continuation, average or parent success cannot license the candidate. If the candidate fails, preserve the default, identify the limiting stage and do not change the cutoff.

One fit on a single RTX 4090 D, up to two hours. One serial inference owner, up to three hours. Each uses two CPU cores, 16 GiB host RAM and 18 GiB allocated device memory. Source preparation, scoring and independent recount each use one core and up to 5 GiB for two hours. Zero swap. Keep individual text, original works and records local.
