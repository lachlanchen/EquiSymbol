# Can a short visual reader predict the evidence a deeper reader will use?

[Previous reader](../visual-phrases/) · [Earlier feature prediction](../context-words/) · [Training pages](../reading-transfer/corpus.md) · [Independent documents](documents.md)

The six-block reader found both pictured answers on 152 and 149 of 385 articles. On the Chinese reviews it spelled 6 and 5 of 40 answers. A better visual alphabet alone is unlikely to resolve the errors. The [earlier camera comparison](../visual-features/) eliminated nine tenths of visible recognition errors but recovered only two additional answers out of 512. A small language model needs a way to learn which regions matter together.

## Proposed change

Predict the distribution of **pairs of contextual picture features** under the answer the model is about to quote. In [I-JEPA](https://arxiv.org/abs/2301.08243), a representation of visible material predicts representations of hidden regions. Here some visible marks are covered in learning. A frozen teacher sees the complete page. The short reader predicts a distribution over intervals. In training only, both distributions induce mean embeddings using the deep reader's feature space. This is supervised distillation with a predictive auxiliary objective. It uses ideas from [kernel mean matching](https://jmlr.org/papers/v13/gretton12a.html). The model does not reconstruct missing pixels or see answer options.

Start with the same [quantized visual dictionary, optical observations and multilingual initialization](../visual-phrases/training.md). Train an intact 12-block reader, Deep, on all 335,002 questions, three traversals, in the original minibatches. All paired questions remain paired. Use the original schedule and objective, with constant multiplier two on CMRC, DRCD and DuReader questions and one on English. Use the mean over the original batch, without renormalizing weights. The pair term retains coefficient 0.25 with the same per-pair language multiplier. No extra corpus or external predictions. Fix Deep at the last update.

Initialize three students from that identical trained state. In groups of three consecutive blocks, keep the first and linearly fade each of the following two to the identity across the first traversal. Train the remaining four for two further traversals. Keep the width, visual codebook, glyph endpoints, pen, spelling model, camera and stop rule. Each student sees identical data, corruption and update schedules. Use the original weight decay and cosine schedule with lower peak rates $2\times10^{-5}$ for the transferred language layers and $10^{-4}$ for the optical interface and answer head. Use a common fixed seed 617231. Store the state of the separate masking generator when checkpointing.

For half of the training rows in expectation, cover each lexical run on the passage independently with probability 0.20. Keep its address, length and structural boundary flags. Replace its identifier by the unknown identifier and zero its optical features and explicit question-match channels. Leave the question visible. This is a missing-information intervention inside the reader. Boundaries and neighboring match patterns can still carry evidence. Do not conceal anything for ordinary inference.

## Three short readers

For every legal pair of glyphs $i\le j$ with $j-i<96$, use $p_{ij}$ and $r_{ij}$ for the student and teacher probabilities. All three students receive the same weighted supervision, pair term and a distillation term $0.5\,T^2\,{\rm KL}(r_T\|p_T)$ over the full interval distribution, $T=2$, with the question's language weight. **Posterior** stops here.

Extract the teacher's 96-dimensional normalized local input to the three-mark mixing operation, before dropout. Center across passage positions, then divide each vector by its Euclidean norm floored at $10^{-6}$. Denote a resulting vector by $h_i$. On **Forecast**, add twice the following squared distance to the per-question cost, with the same language weight, using $d=p-r$ at ordinary temperature.

$$
D=\frac{1}{3}\left(\left\|\sum d_{ij}h_i\right\|^2+
\left\|\sum d_{ij}h_j\right\|^2+
\left\|\sum d_{ij} h_i h_j^\top\right\|_F^2\right).
$$

**Shifted** uses exactly the same term, after rotating the vectors by half the passage length (floor, cyclic). Both distributions still refer to their original addresses. This leaves every ordinary distillation target intact. The displacement changes which pairs count as nearby errors. A distance can vanish for distinct distributions. Retain the proper log loss and measure what the readers actually return. The teacher supplies no feature, coordinate or score to a deployed student.

## Decision before fitting

Reuse the [385-article print comparison](../context-words/fresh.md) as development only. Run all three short readers on both typefaces with original and erased question content, plus Deep as a diagnostic. Preserve the earlier Bound answers and audit identity of the input bytes. Seal all new replies before joining targets. Give collections equal weight. Resample whole articles independently inside each collection, 10,000 paired PCG64 draws, seeds 617232 through 617235 in original collection order. Carry both questions and prints together. Use 2.5 and 97.5 percentiles.

* To credit the forecast objective require positive lower limits for Forecast minus **each** of Posterior and Shifted on locating both answers, for each typeface. Otherwise nominate Posterior. Shifted and Deep cannot be promoted.
* Require the nominee's macro paired lower bound against Bound to reach −3 percentage points on individual location and spelling, and −5 on both correct, separately by print. Require positive lower bounds for individual location against erasure. Publish the individual collections, including losses. On failure retain Bound for the fresh powered comparison. Always carry the preselected short nominee and Bound separately to the new documents. Never choose using a fresh outcome.
* Report full parameter counts including fixed integer assignments and all learned components, deployment bytes, training and inference costs. A result on selection cannot establish open-ended conversation, translation or the interpretation of arbitrary historical writing.

Use one RTX 4090 D, a single CPU core, 20 GiB host memory, no swap, at most 20 GiB allocated on device and two hours per training or inference stage. CPU preparation and scoring use one core, at most 8 GiB, no swap and 90 minutes per stage. Require finite gradients, an actual update, an exact comparison of the structured moment with a dense small example and its gradients, a numerical checkpoint replay, and room for the longest training batches before proceeding. Reset trial states. Keep the original and new data, private predictions, full marks, and weights local. Publish code, aggregates, limitations and integrity receipts. Register any change of execution before using it on the new documents.
