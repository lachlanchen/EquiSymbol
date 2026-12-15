# One-board sizing

The [input check](inputs.json) reproduced the parent and the two fresh output heads. Their common body has 54,489,798 learned values. The first host check of actual assignments included both halves of eight original updates. The longest sources contain 4,096 cells and the longest programs have 2,048 slots. The full passes must check every target on the device.

Two GPU launches ended before taking an optimizer step. The service's allowed CPU list did not pin the process on this host. The next launch pinned the process but the diagnostic asked the original continuous pen for a categorical vocabulary. The [corrected sizing trial](trial.json) used processor affinity, retained that pen's real training loss and compared categorical operations only on the two new readouts.

| Writer | Total trainable | Peak allocated GiB | 128 sampled updates, s | Projected training, min |
| --- | ---: | ---: | ---: | ---: |
| Repeat | 54,752,710 | 6.70 | 13.42 | 78.9 |
| Dense | 64,148,422 | 7.50 | 15.78 | 92.8 |
| Shared | 54,683,238 | 6.69 | 13.96 | 82.1 |

The peaks include the loss comparisons, the eight stress updates and the timing sample. The projections extrapolate just the sample and exclude initialization, checkpoints and receipt writing. The final resource snapshot in the trial covers the last arm's device peak. Each row uses the separate peak since the previous counter reset.

On 2,112 rows of 37,729 scores the chunked loss agreed with unchunked cross-entropy to relative error below $10^{-7}$. Relative gradient norms of the differences were below $5\times10^{-7}$ in float32 and 0.0046 with bfloat16 matrix products. The mixed-precision implementation rounds products and partial sums at different points. It does not give bitwise gradient equivalence. The Shared search reproduced 128 exhaustive modes. No updated weights survived. Full fits use the [fixed schedule](design.md) and [decision rules](evaluation.md).
