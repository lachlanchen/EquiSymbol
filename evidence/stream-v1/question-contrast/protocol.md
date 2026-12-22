# Can a visual language model tell two questions about the same page apart?

[Earlier paired reading](../ink-prediction/) · [Learning with small gains](../reading-gain/) · [What the writer paints](../../../equisymbol/visual_dialogue/surface.py)

When a question changes, the page can stay exactly the same. On the earlier 256 passages the original 8B reader answered both questions on just 23. An update predicting the next visible marks raised this to 100. Both questions on 156 passages still did not receive correct answers. On bilingual photographs [using the writing again](../answer-scene/) helped locate evidence but held the wording fixed. Here we change learning **before** the writer commits to its reply. We ask if the first mark that distinguishes two answers can direct additional learning to the differences between the questions.

This design follows the metadata and paper and precedes downloading examples, any study fit or prediction. Current single-gain training on the earlier English and Chinese comparison is separate. Its weights and results will not determine these choices.

## Population

Use [MTVQA](https://aclanthology.org/2025.findings-acl.404/) by Tang and colleagues, [ByteDance release](https://huggingface.co/datasets/ByteDance/MTVQA/tree/7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9c), CC BY-NC 4.0, for noncommercial research. Keep every test image and question, including failures, in the publisher's split. Report native labels separately, release sizes and any discrepancy from the article. Do not use test answers to prepare, select or train a reader. Seal the complete list of requests, identifiers and hashes first. Keep source files, questions, replies, images and case text local. Retain an independently checked grade ledger without publishing the underlying page or answer strings. Pretraining exposure is unknown.

Use at most one pair per training image. Order the distinct nonempty questions within the page by SHA-256 of the exact UTF-8 question with prefix `contrast/469/question/`. Use the first two, before checking the answer, no search for a useful contrast. If only one question exists, use that question for ordinary supervision. Use the first listed nonempty reference for each teaching example, with the native end action. If a target is invalid or exceeds 48 decisions including end, remove the affected example without replacement inside the page. Use a single question as a singleton. Retain equal-answer pairs with their ordinary supervision. Report every reason an example is excluded. Check test collisions by decoded source pixels across both main splits, and by byte and question identities. Bar all matching test pictures from training. Use each training photograph only once, in stable hash order. Select up to 4,096 such pages, cycling through the observed languages equally while available. Use all eligible questions on those selected pages up to the limit of two. Keep the control and both proposed learners on exactly the same data and order.

## Learning

Use the full Qwen3-VL-8B backbone and the published [Ink update](../ink-prediction/). Freeze both. Train the same 20 normalisation vectors in the last ten blocks, 81,920 coefficients, with the [centred gain constraint](../reading-gain/protocol.md). Use anonymous printed questions only, no prompt containing a lexical duplicate, no OCR, no language tag, no answer choices and no next question at inference. Keep the exact photograph and question fixed across the three learners. The teaching histories are the original answers with the ending, under ordinary teacher forcing.

Compare four systems.

1. **Ink** with no change.
2. **Answer**, ordinary negative log likelihood of all reference actions including end. Give equal weight to each decision within a question and equal weight to questions.
3. **Index**, the same loss plus one squared contrast over the first distinct native actions in each pair.
4. **Paint**, the same loss as Index, pooling all native paths on each side of the first visible fork. Use the exact physical paths, including their boundaries.

For two questions sharing a page, advance along their common reference history up to the first different native action. At that history let $X,Y$ be the two disjoint events, with $X$ observed for the first question and $Y$ for the second. For Index use singleton actions. For Paint walk the two paths to their first different edge, and take each event to be **all** legal actions traversing that edge after that path prefix. Include a boundary when a shorter path would close. Sum model probabilities of all actions in the event. Use the same two events for both model states. Define

$$
 r=\frac{p_1(X)p_2(Y)}{p_1(X)p_2(Y)+p_1(Y)p_2(X)} .
$$

Add $(1-r)^2$ to the per-question cost of each member of that pair. Assign zero extra cost to a singleton or to identical histories. Do not apply a contrast to later answer histories. Compute the four masses by log sums and the odds by a sigmoid, leaving out constants shared by each question. Both additions use the existing forward computations. Report how often the losses are actually different. No teacher external to the corpus or new inference stage.

This is a matched comparison. A crop may contain both a name and a price. Evidence for a mark common to both questions cancels from the assignment probabilities under a multiplicative common nuisance model. The [conditional likelihood for matched observations](https://web.stanford.edu/class/stats364/notebooks/Matched_pairs.html) motivates taking the odds of the two possible assignments. The [complementary-image VQA study](https://arxiv.org/abs/1612.00837) changes the photograph. Our extra loss compares questions on the same photograph. It differs from preference learning from a ranked pair of whole replies. There are two correct replies to different questions. Assignment can be perfect even when neither answer is emitted. Count only independently written answers in the primary test.

Establish in Lean a statement with its assumptions for calibration of this contrast, the change from summing paths to comparing singleton addresses, and a limitation on what pairing alone can recover. Account for ties, proper scoring and a reader which does not respond to the question at all. Check normalisation, the analytical pullback, variable-length paths, actual bank membership and causal positions in independent tests. Include any selection or reference conventions under which the calibration result need not apply.

## Evaluation

Use the same shortest-answer instruction in English on all language collections, asking for a short answer in the question's language, following the paper. In the pictured condition the question can only come from pixels. Use full image input with a 768-position budget plus up to 384 for the question. Preserve pixel sequences, unshaped code inputs, shaped display and response termination separately. Allow a maximum of 48 writing decisions including end. Use the same deterministic physical path decoder for each arm. No retries after a model response. A cap, invalid packet, rendering failure or invalid readback earns zero.

Primary endpoint is the mean of the nine **per-language** complete exact response rates on all test questions. Use Unicode NFKC, case folding, collapse whitespace runs and trim ends, keeping punctuation and numbers. Any complete listed reference suffices. Report also case-sensitive exact, the overall question-weighted result, termination, and both correct on the first two distinct questions per test image in the same hash order. Include equal-reference questions and separately report those with different first references. This is a study score, not a leaderboard score.

For additional controls take the first 64 distinct test images in each language by SHA-256 of decoded image identity, or all if fewer. Use both of their first two questions when possible, otherwise one. On Ink and Paint also read them as ordinary typed prompts with the same instruction and image. On Paint additionally present the next image of the same language in the cyclic order, keeping the original **pictured** question fixed. Do not exclude valid coincidental answers. Compare all sources with their exchanges. Keep photographs as units for resampling. Include complete scores and counts of physical response changes. Report cases where a mark has no named printed form or requires a byte fallback. Repeat the original post-fit check with fresh weights before interpreting any result.

For differences resample images within each language 10,000 times (NumPy PCG64 seed 1200469), carrying all their questions and all four arms together. Report the 2.5th and 97.5th percentiles. For multiple records of the same image within a language keep them together. Disclose any cross-language image overlaps and check the comparison treating those as one cluster if they occur. Report the two controls separately with the same resampling principle and seed 1200470.

* To claim an improvement from training on this collection require a strictly positive lower endpoint for Answer relative to Ink on the primary endpoint.
* To claim a benefit from learning the physical fork require strictly positive lower endpoints for Paint relative to Answer and relative to Index on that same endpoint. Also require a positive lower endpoint for Paint over Ink on both correct and over its exchanged images on exact.
* Report all language reversals and strata regardless of decision. In no case do gains on this one task replace the default reader or establish broad retention. Offer the resulting reader for research only. Preserve the other weights and all failures. No checkpoint choice or extension from the test results.

## Resources and verification

Use one RTX 4090 D at up to 94% allocator allowance, 20 GiB RAM, no swap and one CPU core. One model owner. Limit training to eight hours and each generation stage to eight hours, data preparation and each audit stage to two hours apiece. Permit reset training-only preflight and resumable output blocks. Fix detailed optimiser, source projection, packet, shaping, control and batching rules separately before any real update. Include reader coefficients, full parameters, allocated and reserved memory, end-to-end times, power counter readings and failures. Authenticate all four model outputs and controls before the first main test grade. Validate aggregate results independently from the physical records.
