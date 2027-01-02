# Learning schedule and calibration

The [trial](protocol.md) uses [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) as a shared local backbone. We checked the configuration and tokenizer before this schedule. Of 8,286 glyphs, 7,569 have a one-token action. The other 717 use the equal mean of their constituent rows. An ordinary token is admitted only if its entire decoded byte string is a valid sequence of one to sixteen supported marks. End of message is the sole stop. Run ties use the original vocabulary order after the stop, followed by new singletons in glyph order.

## Data

Recover the [prior roster](../following-ink/course.json) in source order. With PCG64 seed 30270306 sample 8,192 entries separately in each of its three course numbers, without replacement. Preserve existing camera perturbations. Keep all examples whose original index is divisible by 1,024 for calibration only. Retain the same user and assistant boundaries on all examples. The user header contains “请将以下英文原文翻译成简体中文。保留数字、名称和事实，只输出译文。” followed by two line breaks. Only the source glyph run addresses follow. There is no example in the header. Unknown observations keep a separate input action. Do not allow the payload to create header controls.

Take the ordinary merge segmentation of each training and calibration answer where legal. When an inadmissible token occurs, take the longest available next run repeatedly from the beginning of that answer. Use this convention only for supervision and the fixed-history calibration loss. Require the resulting trajectory to recover the original physical cells. Append the stop. Preserve all calibration entries.

## Fit

Reuse all 36 causal blocks in bfloat16. Add rank-eight query and value residuals in blocks 19 to 36 (one-based), scale 2, no bias, standard linear initialization on the input and zero output factors. Optimize the four factors in float32 with AdamW, betas (0.9, 0.95), epsilon 1e−8, decay 0.01, gradient norm clipped at 1. Linear warmup to 0.00006 for 5% of updates then cosine to one tenth. Use the earlier length-aware grouping with seed 30270228. Start from at most 2,048 allocated sequence positions per step. Before learning, check the update on the largest reply projection and full-step allocation, halve the cap on a capacity failure and rebuild from scratch. No validation-based early stopping or weight selection within this pass. Score all legal projected rows for the designated action loss, including stops. Only generation masks the remaining width. Exclude padding. Keep the terminal update and its complete schedule.

## Choice

Use the total negative log probability divided by the total action count on calibration. On the winning weights, render the first 128 calibration examples in original order by each decision rule. Compare mean chrF2 using the original translation code, including partial replies. Never choose from the evaluation scores. During generation we cache the attention keys and values for each preceding glyph run. Grouping uses the same logits and a float64 sum of relative masses. An exact tie keeps the lower branch. Record the appearance and direction of changes. A win of the grouped decision on an illustration alone does not establish a gain.

Before the benchmark, check the token projection against the original rows, the terminal weights against a separate reload, the cache against a full prefix on actual examples, and a mixed-width segmentation with competing branches. Preserve diagnostic failures and edits. History length is bounded by 512 compressed positions with no truncation. The test uses the existing camera section limit of 240 input marks and the earlier 128 output limit.
