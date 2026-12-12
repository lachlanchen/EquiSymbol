# How many gated channels can the corpus model spare?

The [symbol experiment](symbol/README.md) found a workable way to spend fewer parameters on infrequent outputs. In this model the 16 feed-forward layers still use 53,084,160 parameters. Can ordinary dense layers with fewer internal features reproduce the same predictions? Activation-based scoring has precedents in [Wanda](https://arxiv.org/abs/2306.11695) and [FLAP](https://arxiv.org/abs/2312.11983). We use quadratic reconstruction in the spirit of [Optimal Brain Compression](https://arxiv.org/abs/2208.11580) and [SparseGPT](https://arxiv.org/abs/2301.00774). This is an application to a compact bilingual model, without a claim of priority for pruning or least squares.

## Intervention

For a frozen input to one feed-forward block, let $A$ be its post-gate activations with one column per channel, and $W$ its output map in row convention. Compute $H=A^\top A$ on actual causal prefixes. Keep the largest $H_{ii}\|W_i\|^2$ as a group, breaking ties by earlier index. Preserve the original order. Delete both input projections and the output row of each removed channel. No sparse runtime, output correction layer, teacher or added parameters.

Use the same kept set $K$ and deleted set $D$ in each paired comparison. Plain deletion keeps $W_K$ unmodified. Reconstruction adds

$$C=(H_{KK}+\lambda I)^{-1} H_{KD} W_D,\qquad \lambda=0.01\,\mathrm{mean}(\mathrm{diag}(H)).$$

Evaluate by a Cholesky solve. Check the ridge objective against zero correction on every layer. Keep four fixed widths 1,664, 1,600, 1,472 and 1,344, removing 64, 128, 256 and 384 channels per layer. Construct a genuine smaller network with new tensor shapes. Do not alter the ongoing training process, optimizer or evaluation addresses.

## Measurement

Use the exported corpus states at steps 8,192 and 32,768. For each of the 13 collections sample four train and four development windows of 513 symbols each without replacement at stride 513, from the screened streams. Seed PCG64 at 771040 plus twice the source index, adding one for development. Cache training Gram matrices per layer in float64, from model activations computed in float32. Share the original-prefix calibration among all widths. Do not fit to development. Both snapshots use identical sample addresses. Context windows in the same source may be related, and the source development sets also inform pretraining.

Score all 512 targets per window. Report per-source loss, top-one accuracy and agreement with the original, the infrequent output stratum, measured forward throughput and exact parameter counts. Paired intervals on the equal-source mean resample the 13 collections 10,000 times with PCG64 seed 771042 and reflect sensitivity to source mix. Restore the full network as an identity control. Use the same one low-priority CPU thread, no GPU or swap, 4 GiB and at most 90 minutes per snapshot. The clock provides a rough check, not an end-to-end generation benchmark.

Advance the smallest width and rule whose mean development loss increases by at most 0.03 nats per token at **both** snapshots, with no single-source increase over 0.10. At equal size prefer the lower worst mean loss, then plain deletion. The later instruction-tuned assistant must separately clear its transfer and serving controls before deployment. If no width qualifies, retain the full feed-forward path. No compression result here can decide the language model's training checkpoint.
