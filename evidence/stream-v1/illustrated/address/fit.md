# A bounded reader for title spans

The [selection](selection.json) fixes 128 illustrated and 128 English
families for the [test](plan.md). The English set comes from 5,962 eligible
families. Keep the earlier illustrated exclusions and remove the additional
English families. Use the earlier family partition. Supply one question
for every eligible training head up to 96 cells. Add nine more for every
illustrated or single-CJK-character head, three for the original books and
affix groups. Set one in four invitations in the other language on average
or more often. Use variants of ordinary lexical requests, competing
subjects, questions embedded in a second stream and requests about a
supplied drawing. Training prompts come from patterns and the existing
editorial exercises. They are supervised localization examples. Exclude
any exact held question. Maximum combined length 256. Keep hashed original
development families for selection, one question per eligible head, with
three extra for illustrated or single-CJK-character heads. Use all these
calibration cases without peeking at the new test answers.

Use ink averaged to 16 by 16 after aspect-preserving rendering on white.
The code arm uses the first 24 bits of the shape digest as four six-bit
coordinates into a Sylvester matrix. Ignore metadata. Append role and
position features in the same way in both arms. Hidden width 64, four
convolutional blocks with receptive dilations 1, 2, 4, 8, two self-attention
updates, a 16-dimensional start–end interaction plus unary terms. The
masked softmax permits only spans of length 1 to 96 wholly within one
source. Equal strings share target mass. Tie by first flattened start and
end. No length or case correction at inference. Reject out-of-range
requests and record all failed trials in full denominators.

Before learning, seal encoded questions, visual features, candidate
occurrences, code collisions, initial weights and schedule. Compare four
epochs in batches of 256 with length grouping, keeping the short last
groups. AdamW at 0.0015 with 5% linear warmup, cosine ending at 0.00015,
betas 0.9 and 0.95, decay 0.01, clip 1. Use FP32 parameters and FP32
losses, with BF16 matrix kernels during training. Evaluate in FP32 after
each epoch, keep the lowest average marginal log loss, earlier in a tie.
Use seed 71643 for both. Stop on a nonfinite update. Keep every held
request out of training and checkpoint selection.

One 4090 at a time. Limit each fit to two hours and 16 GiB of allocated
GPU memory. Allow up to four hours and 19 GiB for the complete comparison
with the original author. Up to two host cores and 12 GiB for GPU jobs,
one core and 5 GiB for 90 minutes for each preparation or audit. Disable
swap. Archive raw responses locally. Report actual clocks and memory.
