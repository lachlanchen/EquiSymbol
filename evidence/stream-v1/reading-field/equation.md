# One pass to choose the evidence

[Protocol](protocol.md) · [Proof](principle.md) · [Page selection](material.json) · [Network](../../../equisymbol/visual_dialogue/reading_field.py) · [Experiment code](../../../research/reading_field/)

## What the reader sees

Each user turn starts with the page. For a second look the next image is an unmarked crop of the original page. The only text then follows.

> Answer the question about the document. Give just the short answer, with no explanation.
>
> Question: {original question}

Keep one line break before “Question” and one space before the original wording. Use the released chat template. Never put a location name, bounding box, prior answer or answer category in the request. For each visual budget $N$ choose a grid of $h$ rows and $w$ columns with $0.8N\le hw\le N$. For an upright picture of width $X$ and height $Y$ minimise

$$|\log(wY/(hX))|+0.45\log(N/(hw)).$$

Prefer the larger area, then fewer rows, then fewer columns. Resample RGB to $32w\times32h$ with bicubic interpolation and use the original patch processor without a further resize. This gives even narrow regions a high-resolution view. Overview uses $N=384$, Whole 896, the second image 512. For each $h,w$ search every $\lceil h/4\rceil\times\lceil w/4\rceil$ rectangle, visiting rows from the top and positions from the left. Take the first maximum. For Centre use the same dimensions, breaking any middle ties towards the top left. Round region edges outwards on the original pixel grid.

## What changes in training

Use the two pinned backbones in bfloat16 with scaled dot-product attention, including the original tied output weights on 2B and separate output classifier on 8B. Record two rows of attention logits at each language block from the actual normalised projections and actual rotary phases. Repeat each key head over its associated query heads. Use float32 for dot products with TF32 disabled and the original head scale. Retain those two rows in binary16 for the learning and deployment paths. In the transfer test keep the underlying float32 observations too. No captions, attention rollout or full attention matrix are needed.

All fits use exactly the [4,096 chosen training pages](material.json). Each word has equal target probability in a phrase. Divide its probability among sites by the proportion of its bounding box intersecting each site. Use the site distribution and categorical cross entropy in nats per page. For each head, separately for the second row and the change between rows, subtract the spatial mean to compute the spatial variance. Average these variances over pages and take the square root, with a floor of 0.1. Divide both coefficients of that head by this training scale. There is no need to centre at inference because the additive constant cancels.

Optimise the coefficients from zero with Adam, moment coefficients 0.9 and 0.99, stabiliser $10^{-8}$ and an added loss of $0.01\|\theta\|_2^2$ on the coefficients **before** dividing by training scale. Use a batch of 64 pages and 18 complete passes. Shuffle in original archive order using a CPU PyTorch generator reset to 1210410 at the start of each reader. Use a cosine schedule from 0.004 to 0.0002 over the 1,152 updates. Keep the terminal coefficients only. Fold the division into them for inference. **Field** has two coefficients per head, 896 on 2B and 2,304 on 8B. Report the frozen backbone and its cost throughout. The small number of fitted coefficients does not make the complete reader small.

Before collecting training observations, require the first three actual training pages at each scale to pass the following checks. Compare both sampled rows with independently projected full matrices in the first, middle and final blocks. Check that installing the hooks leaves the last hidden state bit-identical, that unpadded and padded neighbourhoods agree, and that every returned rectangle and glyph stream reopens. Use coefficients drawn once from a normal distribution with standard deviation 0.001 and seed 1200410 for this check. Do not use them to initialise training.

## What counts as answering

Run one question at a time. Begin with the shared observation pass. Rotate the order of the answering conditions cyclically by question index. Reuse the stored prompt state to write the Overview answer. For all other answers start a new model context. Reuse a second look only for exactly the same input tensors, question and original region, recording both addresses. Preserve the original RGB crop as a glyph in its own EquiSymbol packet separate from the written response. The region is evidence chosen by the new layer. The photographed page can contain any shapes. The writer is still constrained by its pretrained spelling inventory.

Use the existing [visible output rule](../../../equisymbol/visual_dialogue/surface.py). At each step the pretrained output projection scores possible continuations. The chosen marks must pass through the visual interface before their feedback address enters the next step. Replay the entire trajectory from the returned ink. Keep raw and displayed packets when their surfaces differ. Accept the two original end events. After 64 decisions without an end event retain the complete trace and score zero. No extraction, rewriting, reranking or answer repair.

Use one 24 GB card, a 94% allocator ceiling allowing space for driver and concurrent display use, one CPU core, 20 GiB host and zero swap for a model stage. Recheck at most 8 GiB host for the CPU-only audits. Report whole-board consumption for the measured intervals when the counter is available. Distinguish shared prompt work, repeated visual positions, second looks, generated decisions and equal-input reuse. A runtime on just the non-reused subset is not a matched service comparison.

Verify the byte hashes and training links of **both** complete runs, their inputs, scores, all selected pixels and all visual returns before the first answer join. The [original tests](protocol.md) apply unchanged. In addition, at both scales report how often the [stability bound](principle.md) suffices to certify the selected Field region against rounding the two observation rows to binary16. This is a diagnostic of numerical storage of a visual measurement, independent of answer accuracy, and confers no deployment privilege. Use all transfer cases, including ambiguous and incorrect selections. Keep the diagnostic after the primary predictions and never replace a crop.
