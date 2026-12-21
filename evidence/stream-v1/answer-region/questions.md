# Questions absent from the region training set

This secondary check was added after generation, during reconstruction and before reading the aggregate scores. Nothing is fitted or selected here. We retain the [original criteria](protocol.md).

Split validation requests by exact membership of their rendered question pixels in the 6,468 requests retained to fit the region predictor. No photograph crosses that boundary. An unseen rendering can still ask a familiar question in slightly different words. The answers and photographs can also differ systematically between the groups. This is a descriptive check of transfer, with no claim of a treatment effect of familiarity or absence from pretraining.

Within each group report the same intersection over union, answer and joint results for intact requests. Include the six intact comparisons and original changed-question contrasts with the same resampling procedure, reporting all results in the [receipt](questions.json). Also report distinct question counts and the mean of per-rendering means to indicate how much repeated requests matter. Use only the released digests and the original private measurement ledger. Verify the two group totals reconstruct the reported averages and the independent calculation of every interval within $10^{-10}$.
