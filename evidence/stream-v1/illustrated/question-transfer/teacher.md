# Sampling request contexts from the frozen language stack

After the [selection](selection.json) was closed, before any generation,
fix 12,288 text-only requests to the local Qwen3-VL-2B-Instruct revision
89644892e4d85e24eaac8bacfd4f463576704203. Two languages, six tasks,
eight voices and eight modifications of style each receive sixteen draws.
Use seed 953177, BF16, temperature 0.95, nucleus 0.93 with no top-k
restriction, groups of 64 ordered by prompt length, at most 96 new tokens.
Keep incomplete generations as failed draws. Record every output token,
including the actual stop, privately.

Use only fictional stand-ins. Single-title examples concern a Chinese
character, an English word, a definition or a pictured quotation. In
a two-title request both stand-ins must occur in order with an explicit
choice of the first or second. Require one line, completed, within the
language and length bounds in the sampler, no explanation or role tags,
exactly one occurrence of each requested stand-in. Deduplicate the
accepted frames within task and language. The fixed punctuation removal
and substitution rules apply only when assembling the training set.
Reject a bucket with fewer than 16 distinct frames. Report the number of
accepted frames, duplicates and rejected draws before supplementation.
No regeneration or human selection of useful phrasings. This supervision
comes from a pretrained model with unknown prior data. Matching the
training examples does not match the teacher's pretraining or sampling cost.

Use one 4090 D, at most 19 GiB allocated, two CPU cores, 16 GiB host
memory, zero swap and a two-hour limit. No network inference or updates.
Neither the held question strings nor the indices, answers and pictures
enter any teacher prompt. See the [study plan](plan.md).
