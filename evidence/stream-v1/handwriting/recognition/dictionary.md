# A shared dictionary for 24,956 readings

A wide balanced symbol code can be evaluated without fitting a weight
for each of its coordinates. The [largest learned block in the camera](../character/selection.json)
is a matrix of 24,956 independent rows of width 128. Changing the
coordinates alone cannot make this information disappear.

## Replacement registered before training

Use only the [development-selected](plan.md) reader. Normalize each row
and split its coordinates into 16 disjoint blocks of eight. For each
block fit a 256-vector Euclidean dictionary in eight dimensions. Fit a
second such dictionary to the remaining residual. Use 30 iterations of
Lloyd assignment and centroid update per stage, initial rows from
PCG64(841038) without replacement. Preserve an empty centroid.
Save two one-byte addresses per block and the 32 shared centroid tables.
For an ordinary score, concatenate summed atoms and normalize once
per complete row. No truncation of the alphabet, top-k shortcut or
post-hoc spelling fix. Keep the balanced addressing and verify that
normal and orthogonal-basis decoding agree. The conversion uses ideas
from [product quantization](https://pubmed.ncbi.nlm.nih.gov/21088323/)
and [additive quantization](https://proceedings.mlr.press/v235/egiazarian24a.html).

Measure the direct conversion. Also test a continuation that adapts to
the new geometry. Keep integer addresses fixed. Refit the student
and shared atoms using the **Faces** training order, first 12,288 steps,
same transformations, seed and objective with an additional
0.5 times KL from the selected uncompressed model's full-width logits
on the same input at temperature one. Include a dense continuation with
equal draws and distillation. Use learning rate 0.00025 for both,
warmup 256 steps, matching cosine decay and optimizer. Use terminal
weights. Neither the Qwen tower nor held inputs are needed in this stage.

## Decision

Count all continuous parameters, all discrete selections, actual
checkpoint bytes, peak memory and time. A packed result needs at least
10-fold storage reduction **in the class table** versus FP32 including
addresses. Report the smaller whole-model savings separately. Keep a
second count assigning one parameter per discrete choice. State the cost
of unpacking for faster serving. The exact glyph is still a separate
residual channel, independent of the size of the reading dictionary.

The candidate is the compact **refit**. Offer it only as an optional
decoder if the [calibration](plan.md) conditions hold against both the
selected reader and dense refit (1.5-point margin on every cohort,
2 points on false singleton decisions and the unchanged confidence rule).
Require the same field integrity tests. Do not make application changes
from external results. For an accuracy retention claim also require
both writer- and character-cluster lower limits on the new handwriting test,
relative to both controls, above −1.5 percentage points. Include all
nonqualifying results and the original direct conversion. Record the
largest normalized row displacement and verify a sufficient stable-argmax
test on every calibration item. A negative test leaves stability undecided.
Uncertain or changed names never overwrite source images.
[Resource limits and source rules](plan.md) apply throughout.
