# Can a question predict the missing part of a page?

The [earlier visual test](../visual-reading/) found 640 questions where the camera could show every mark of an accepted answer and the reader still failed even with separated glyphs. [Averaging possible optical readings](../visual-uncertainty/) did not fix that problem. Learning which evidence a question calls for is a distinct problem. We propose to teach a reader by taking **both** candidate answers out of its visual context. The same damaged page must support two different predictions of missing content.

This experiment is distinct from [assigning visible answers](../reading-transfer/training.md). The earlier fits have started. We fix these objectives before either continuation is scored. Reuse its scanned and digital development sources for a matched comparison. Seek an independently screened panel for replication.

## Common representation

Start each model from the same [Shared](../glyph-context/) weights, without any continuation. At inference the student receives the ordinary pictured question and full page and can choose any valid interval. The teacher and auxiliary predictor are absent. The camera, palette, spelling and drawing paths and the shared recurrent weights stay fixed. Allow the existing query features to affect the reader before all recurrent passes. This intervention changes how the existing encoder uses evidence and leaves the encoder weights available unchanged to the pen.

Both arms start over with the same 335,002 training questions and the same two traversals, batches, paired assignment loss and learning rate as Interaction. Make its existing 18-by-128 layout projection at the entrance to the visual trunk trainable as well. Gradients can now travel through all six passes of the shared trunk to this projection. Optimize precisely 1,598,434 deployed scalars in each arm. The recurrent matrices, standalone projections of individual marks and all non-reading heads must retain their bytes. No new inference weights are permitted.

## Predict a difference between two missing meanings

On each of the 45,842 training pairs, the same visible passage has two questions whose sets of answer marks are disjoint. For training only, hide the **union** of the two sets on a second view. Erase every occurrence of each accepted answer-picture sequence, including repeated appearances. Leave the questions intact. Set the affected optical rows to zero. Suppress all layout and match features in the second view, so neither geometry derived from hidden ink nor precomputed matches to the full question can reveal it. The locations and lengths of the holes are visible in both copies. Neither copy says which hole belongs to its question.

The fixed target encoder is our own Shared visual trunk on the original passage alone between turn marks. Neither the questions nor the correct addresses enter this attention pass. Average its 256-dimensional outputs at the marks covered by each respective set, counting overlaps within a set once and including every occurrence. Denote the two averages by $t_1,t_2$. Run both questions on their identical damaged page. Average the reader's final question states separately, producing $h_1,h_2$. A shared linear predictor $W$ with no bias maps 256 channels to 256 and starts at the identity. Minimize the auxiliary error

$$
1 - N(W(h_1-h_2))^\top N(t_1-t_2),\qquad N(x)=x/\max(10^{-4},\lVert x\rVert_2).
$$

Subtraction removes every common additive feature, including a page-wide prior shared by both predictions. If both questions produce an identical state, the auxiliary error is one. If swapping the questions negates the predicted difference, the intact and swapped errors sum to two. This fixes the interpretation of the measurement. The network could still exploit the questions alone or the lengths of the holes. Success must be measured on unaltered images without an address cue.

* **Early** uses the intact assignment and answer losses with the entrance projection unlocked. For matched cost it evaluates the extra prediction with coefficient zero.
* **Missing** adds the sum of the pair errors divided by the number of requests in the batch. Both arms do the intact forward pass first and follow the same random sequence. Singletons contribute only their intact loss. Collapse the paired contrast in float32. Clip the combined gradient norm at one. Use the identical per-update AdamW schedule for the extra matrix as for the reader. Discard this matrix after training. Include its 65,536 entries in training costs.

The target is a contextual vector for the hidden part of the page, following [I-JEPA](https://arxiv.org/abs/2301.08243). Question supervision defines the masks and the pairs. The source of the target is a fixed pretrained visual model. This experiment cannot establish the performance of a self-supervised model or isolate what that earlier model learned from an external teacher.

## Measures and action

Keep all 512 printed documents and both clean and compressed views in the [fixed comparison](../visual-reading/protocol.md). Include the erased-question and separate-glyph conditions and the same generator records. Repeat the four-collection, two-view paired procedure of [Interaction](../reading-transfer/training.md), with 10,000 whole-document draws and seed 413099. Give each collection equal weight. The main question is whether Missing increases the fraction of pages with **both** answers correct against Early, averaged over the two print conditions. Also compare each with Interaction, Ordinary and Shared. Preserve the whole panel and a sensitivity without pretraining matches.

Call the latent objective beneficial only if the paired lower limit on the main contrast exceeds zero, no collection loses more than two individual percentage points on average over the two views and the advantage over erasing the question has positive lower limits in each view. Hold the final candidate to the same three criteria against the incumbent from the earlier reading decision. Prefer Early unless Missing wins its primary comparison. If that preferred arm fails against the incumbent, retain the incumbent. The earlier, separate three-point per-collection lower-limit requirement still governs claims of quality against Qwen. Neither the optical response nor its spelling can be selected after observing their grades. Recheck the unchanged writing and completion paths before replacing a working release.

Before publication of any score, authenticate both output archives against their checkpoints. Preserve all materials locally and publish only aggregates and hashes. A new independent claim requires separately enrolled evidence. No reserved test data.

## Cost

Use one 4090 D, one CPU thread, no swap, at most 19 GiB allocated on device and 20 GiB of host memory. Before fitting test the largest ordinary and paired boards and 128 mixed updates after warmup. Reset optimizer and model and require unchanged protected tensor hashes, finite losses and a two-traversal estimate at or below 2,400 s for each fit, using the greater of mean and median time. Allow 30 minutes for this test, 50 minutes per actual fit, two hours for the combined evaluation and one hour per CPU verification under 8 GiB. Retain partial receipts on failure and resume only at a complete authenticated checkpoint within the same limits. Do not alter the number of questions or passes to fit the budget.
