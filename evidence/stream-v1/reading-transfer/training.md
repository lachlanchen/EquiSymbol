# Training answers that change with the question

[Population](protocol.md) · [Reading model](../glyph-context/protocol.md) · [Visual question answering on whole pages](../visual-reading/protocol.md)

For a question $q_i$ and a set of acceptable locations $A_j$ in one document, write $z_{ij}$ for the logarithm of the sum of the unnormalised masses of those intervals. Score two accounts of the same document. Either each question receives its own answer, or the answers have been exchanged. Their log odds are

$$
D = (z_{11}-z_{12}) + (z_{22}-z_{21}).
$$

All four cells come from the two ordinary full predictions. No replacement passage or additional network is needed. Normalizing the score of every interval leaves $D$ unchanged, since each question appears once under either assignment. With independent draws, conditioned on one answer in each of the disjoint sets, the probability of the first assignment is the sigmoid of $D$. The loss is $\log(1+\exp(-D))$. An additive shift for a whole question or a whole answer set cancels. A location-specific shift **inside** a set of repeated answers need not cancel. The second loss alone leaves many failures undetected. A reader can be right about which answer goes with which question and still have almost all its probability elsewhere.

## Course

Use the final Shared model, its original press and the full public training populations named in the [source plan](protocol.md). Preserve its camera, input embedding, early layout layer, complete recurrent context, drawing and spelling weights exactly. Optimize only the late layout projection, all final attention blocks, endpoints and length preference. This restriction leaves the writer's input states unchanged. Check tensor identity separately and verify that the context seen by the writer is unaffected. Inference has the original parameter count and uses an unconstrained choice over all legal source intervals.

Pair distinct questions on a bit-identical page in the order specified by the source code. Use each retained request once per traversal, including singletons. Within successive 64-cell length buckets, shuffle pairs and singles separately without replacement. Use batches of at most 32 requests, keep paired questions adjacent and shuffle batch order. Padding is excluded from attention and from the answer set. For each traversal fix the same permutation and dropout seeds for both fits, starting at 412971. Use the original press without interventions on either the page or the text. Dropout applies to the trainable layers. The canonical print measurements can be shared between both fits.

Compare the untouched reader with two continuations.

* **Ordinary** minimizes the negative log probability of the accepted intervals on the full page, averaged over the batch.
* **Interaction** adds one half of the assignment loss for each paired question. Equivalently, add the sum of the assignment losses over pairs divided by the number of requests in the batch. Keep the original marginal loss, including on paired requests.

Compute both losses on each batch in both runs. Use AdamW with peak rate $10^{-4}$, decay $0.01$, gradient norm cap one, linear warmup for five per cent of steps, cosine decay to one tenth of peak, bfloat16 matrix operations and full precision reductions. Estimate the cost of a complete traversal from time for 128 mixed batches after warmup, using the larger of mean and median duration. Test the largest shape separately. Use two traversals if the projection fits 75 minutes per arm, one if that fits. Otherwise stop and report. Reset the trial completely. Use one RTX 4090 D, one CPU core, at most 19 GiB live device tensors, 20 GiB host RAM, no swap and 100 minutes per fit. Allow one hour on this GPU for the common trial, two hours for a whole evaluation and an hour for each independent CPU preparation or recount (8 GiB). Do not select intermediate states.

## Evaluation

Keep both [newspaper and review cohorts](../visual-reading/protocol.md) in each language from the 512-document comparison. These are repeated development measurements. Ask both original questions about every page. Measure extraction with original glyphs and with the fixed Joint camera on clean and JPEG pages. For each condition use the same ordinary point decisions from the image, count a missing page as a miss, and preserve the original selection and source pixels. No choice between cameras or reading strategies using these results. Include question erasure and one statistic that requires both questions to succeed on the same physical page. Never give the model the answers or any candidate list at evaluation. Require exact source recovery as defined in the original comparison.

The primary outcome is the proportion of pages where both answers are correct. Give the two uncut print formats equal weight within a document and the four collections equal weight. Compare also the proportion of individual correct answers. Draw 10,000 paired percentile replicates of whole documents with replacement separately within each collection using PCG64 seed 412972. The intervention succeeds if the 95% lower limit for its primary advantage over Ordinary is positive, its individual rate is no more than two points lower than Ordinary in any collection averaged over the two formats, and it has a positive lower limit against question erasure for each printed format on the mean individual score. Compare the two continuations separately with the original reader using the same three requirements. Retain the original unless a continuation clears its comparison to the original. Prefer Ordinary if both qualify without a demonstrated interaction advantage. Preserve the full collection results, including misses, both-correct counts, and any difference in timing or in the identity of the evidence.

Use the same original generator as the external comparator, costs through spelling on both image formats and the prior three-point, per-collection lower-limit rule for a quality-matched comparison. The comparison to the generator is about extraction. Measure absolute answer quality and computer time separately. Protect the held-out material and report the additional data and total effort for both fits. A new demonstration on other documents requires an independently fixed roster.
