# Matched training of two visual interfaces

[Design](plan.md) · [Evidence and analysis rules](protocol.md) · [Corpus receipt](roster.json) · [Trainer](../../../research/train_stream_foreign.py)

Run the two fits separately on one RTX 4090 D. Each starts from the released Qwen3-VL-2B-Instruct weights, with the main text and visual models and the independent stroke reader frozen. Keep one row per **original** picture in a private observation cache shared by both fits. The observations, independent CPU schedule and discarded accelerator trials must all be available before training. Check both language paths on the same training prompts. Development likelihood cannot select an arm or a checkpoint.

## Allocation

Check every source and response against its source-local alphabet, including the emitted stop and every image index. An update contains 32 distinct requests. With PCG64 seed 417209, permute the training rows, stably sort each block of 4,096 by the longer padded sequence requirement across arms and then permute the batches once. Partition each 32-row group in order. The sum of the larger supervised counts must not exceed 320 in a piece. Allow 2,048 padded processing positions per piece. In case of allocator failure at preflight, discard the attempt and try both arms at 1,536, then 1,024. These numbers apply to the total across examples in a piece. A single example is never truncated. The two arms share the order, update boundaries and subgroups. The direct training objective includes the log of the sum of probabilities over occurrences of the drawn answer.

Use bfloat16 attention and frozen weights on the GPU and binary32 adapter masters. Each example contributes its mean answer loss including the stop. Accumulate these losses divided by 32 before taking a single AdamW step. Use coefficients .9 and .95, weight decay .01, a global gradient norm cap of 1 and a linear 64-step warmup to .0006, then cosine decay to .00006. Keep the terminal weights. Carry over no optimizer state between arms.

## Timing rule

In preflight, exercise one group containing the longest input and one with the largest sum of supervised counts. Then time 24 equally spaced training groups, including the endpoints. Check the gradients, visual field, single-step intervention and the cached and full forward paths on the first two training inputs in each task. Retain no trial weights. Multiply the 24-step elapsed time by 1,536/24, add 12.5% and add 90 seconds. Take the worse of the two projections. If this exceeds 9,900 seconds, use the first common fraction of updates, taking the smallest divisor in {2, 4, 8, 16} that brings the projection below the limit. Otherwise run all 1,536 updates. Publish the timings, restriction and membership before the two production calls. If no setting qualifies, stop. A hard 10,800-second limit applies to the complete process of each fit, including restoration and checks. An incomplete run supplies no model comparison.

Both fits require at most 20 GiB of host memory with zero swap and 21 GiB allocated on the accelerator. Count adapter parameters, frozen parameters, file bytes and accelerator memory separately. Development results are teacher-forced per-request averages under two distinct factorizations of the reply. Free responses using the original images decide whether either interface works.
