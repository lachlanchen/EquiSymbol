# Can the reader keep all twelve stages?

[Paired result](../evidence-geometry/development.md) · [Training](../evidence-geometry/students.md) · [Original camera](../visual-phrases/) · [Independent documents](../evidence-geometry/documents.md)

A twelve-block reader found both answers on 186 and 198 of 385 development articles. The four-block student trained to match its answer probabilities found both on 131 and 126. Additional supervision on the contextual features did not restore the loss. Does a compact reader have to lose the sequence of twelve transformations?

We keep the residual dimension at 384 and the full depth. Each of the twelve blocks uses eight attention heads of width 32 and 704 feed-forward units. With the visual vocabulary, pen, line reader and spelling path, this gives 21,124,316 learned entries. Evaluate the entire instrument. A lower count by itself does not show an improvement in latency.

This study follows [DynaBERT](https://arxiv.org/abs/2004.04037), [post-training pruning](https://arxiv.org/abs/2204.09656) and [ZipLM](https://arxiv.org/abs/2302.04089). Our question is whether reconstructing **the part of a visual update that can survive normalization** helps conserve the locations the reader can return. Width reduction, compensation and teacher supervision have precedents. We specify the local objective below and compare the added compensation on identical subsets. The calculated bound applies to an isolated branch at its teacher input. Only measurements can establish the effect on later computation or free replies.

## Cut inside each block

Starting exclusively from the trained [Deep reader](../evidence-geometry/deep.json), take the first 128 complete minibatches of the original first training traversal. Count every nonpadding phrase position. Disable dropout and corruption in this measurement. At each attention output and each feed-forward output, call the input to the final projection $x$, its weight $W$, its bias $b$ and the vector entering layer normalization $z$. The residual is included in $z$. Set $P=I-11^\top/d$ with the all-ones vector denoted by $1$. Give each position weight proportional to $1/(\|Pz\|^2/d+\epsilon)$ using the actual normalization epsilon. Compute the weighted mean $\mu$ and covariance $C$ of $x$.

Keep groups with the largest individual $\mathrm{tr}(PW_g C_{gg} W_g^\top P)$. A group is a whole head in attention, or one feed-forward unit. Resolve ties by the smaller original index. Keep the survivors $J$ in original order and denote the remainder by $D$. The two readers use the same group indices. Both copy the unmodified parameters and absorb the removed mean into the bias.

* **Mean** uses $W_J$ and $b+W_D\mu_D$.
* **Project** adds $\Delta$ to $W_J$ and subtracts $\Delta\mu_J$ from the compensated bias. Solve $(C_{JJ}+\lambda I)\Delta^\top=C_{JD}(PW_D)^\top$ with $\lambda=10^{-3}\mathrm{tr}(C_{JJ})/|J|$ and positive floor $10^{-12}$. Use double precision for accumulating the moments and solving. The masks, layers and widths are the same as for Mean.

Report each branch's weighted squared error, penalty and optimality residual on the fitting batches. Measure the actual local change after normalization on the **next 128** complete training minibatches. Preserve the result of feeding both compressed initializations the entire network input as well. Do not select the deployment by a calibration score.

## Matched learning

Register before measuring these moments, either initialization, either learner or the original fresh-panel decisions. The development comparison informed this design. All earlier scores stay in place. First verify a finite update, checkpoint with both random streams and optimizer, reset, and exercise the largest batch layouts. Then use exactly the [Posterior course](../evidence-geometry/protocol.md) including its 335,002 questions, 45,842 pairs, language weights, corruption, supervision, schedule, seeds and 32,388 updates per reader. Keep all twelve narrower blocks active from the first update. No learned mapping serves as a shortcut into the teacher. Only the terminal weights are eligible.

## Comparisons

Repeat the two existing printed panels. Keep the 385 development articles separate from the 357 subsequently reserved articles. The second comparison is a prospective reuse of that reservation. Its native six-block and four-block answers have already been collected. Its reference scores have not informed this design. It is not a third independent cohort. Use the original paired resampling, fonts, reference intervals, content-erased controls, timing order and reader scoring. Measure Mean and Project on both panels and add Deep on the second. Carry the earlier six-block Bound and four-block Posterior outcomes alongside them. Publish all collections, keeping the small Wikipedia sample, the German transfer and the failed three-collection enrollment. Use the unmodified input camera with ordinary deployment on the two new readers and Deep. Measure latency directly from each original picture. Do not change execution based on the outcomes.

* The prespecified compact candidate is Project. Test against the [earlier Bound constraints](../evidence-geometry/protocol.md) on both development and the second bilingual pool. For both prints require positive lower limits against question erasure and lower limits of at least −3 percentage points on location and spelling, −5 on locating both answers. Also require no loss above three points on location or spelling in either of the two main new collections. On failure retain Bound.
* To claim a benefit from the affine correction require positive paired lower limits over Mean on locating both answers in both prints of the second bilingual pool. Report all deviations from Deep and the development effects. A gain over Posterior alone cannot identify a cause.
* Use the original fresh bilingual generator controls, per-collection spelling floor, parameter limit, same device and matched serial speed criteria. Do not transfer a size or speed result to other tasks. Do not transfer the performance of one retrained model to the other.

One 4090 D and one CPU, at most 19 GiB GPU allocation and 20 GiB host memory, no swap, two hours per training or prediction stage. One core, 8 GiB and 90 minutes for each offline audit. Keep all model weights, moments, original pages and predictions private.
