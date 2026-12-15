# Can a reader predict how a question changes the role of a drawing?

[Two](../../page-encoder/glance/swaps/contest/) located 528 of 1,024 requested drawings on Chinese pages. Erasing the question still gave 237 successes. Training with extra distractors reduced the question-dependent margin on English DROP. In a different study [masked question effects](../) helped on one collection but missed the joint criterion. Can a visual predictive loss teach a reader **which** mark the question selects, separately from the decision to return one mark?

[I-JEPA](https://arxiv.org/abs/2301.08243) predicts latent features from incomplete observations. [TC-JEPA](https://proceedings.mlr.press/v306/huang26z.html) conditions visual predictions on text, and [VL-JEPA](https://arxiv.org/abs/2512.10942) predicts an answer representation. This study asks about the interaction of two visual questions with two page locations. There are no caption tokens. Each substitution hides an entire observed answer behind an illustration. The original glyph tape supplies a training target even when the compacted locations and the original answers have different widths.

## Intervention

Reopen the exact [Two schedule](../../page-encoder/glance/swaps/contest/schedule.json), SHA-256 8ae2db8e0383ca20878e7925657cae0f3bbf89419a17bc07d04408f6aae1f8dc. Its unchanged companion, [the original training tape](../../page-encoder/glance/swaps/schedule.json), allows a second reader to see the missing material. Authenticate the packet order, question lengths and original versus altered sites before training. Use every one of 8,192 updates. Both languages have an ordinary packet and an altered packet per update. Within each altered packet, two questions refer to two distinct original spans. In one altered view each span becomes a drawing, in the other the two drawings exchange places. Only the training loss and its targets know which sites were altered. The reader must choose freely at inference, without hints about candidate locations or lengths.

For a pair of questions and two sites, let $h_{ij}$ be the mean hidden state over site $j$ when the question is $i$. On altered pages a site is a single illustrated cell. On the complete page the same site may contain many glyphs. Compute the four-term interaction

$$D(h) = h_{00}-h_{01}-h_{10}+h_{11}.$$

Adding a question-only vector, a location-only vector or a constant has no effect. The orthogonal projection of the four vectors onto their interaction subspace is $D(h)/4$ at the diagonal sites and its negative elsewhere. Thus an arbitrary additive hidden representation cannot solve the directional task. This statement applies at the layer measured. A nonlinear model may still solve it using superficial question–site coincidences.

Use the pre-endpoint 64-vectors. The student applies one shared 64→128→64 head with layer normalization and GELU to the site vectors before taking the contrast. The target network begins as a frozen copy of the initial reader and follows an exponential moving average after each optimizer step with decay 0.996. There are no gradients through the complete page. Predict the direction of its interaction using both altered versions. Add twice the mean of one minus cosine, with each norm floored at $10^{-6}$, to the ordinary Two objective. Evaluate the following variants.

* **Interaction** predicts the four-term direction.
* **Displaced** uses the same loss after moving both teacher sites half a page forward, wrapping inside the original passage. This preserves widths and both questions. Report short or overlapping effects without removing any lessons.
* **Whole** uses the same predictor and matches the four site vectors directly by mean cosine.
* **Detached** evaluates the interaction loss with the student states detached. This still trains the head. Exclude the head from the reader's clipping norm in every arm so that this control recovers the unmodified reader update. Verify its final outputs against Two. Any deviation must be reported.

The underlying endpoint loss, order, input views, starting model, AdamW settings and learning rate schedule are shared. Use independent unit gradient clips for the two modules. Save terminal weights only for comparison, discard the target and predictive path for normal reading, and retain the predictor for diagnostics. Record actual training time, resource use and parameter counts. Also report effective ranks and mean cosine agreement on a fixed sample from training, evaluated after fitting. These are diagnostics for collapse and cannot establish transfer.

## Reading decision

Reuse all [original rotations](../../page-encoder/glance/swaps/rotation/external/) in CJRC, DROP and the single Quoref development example. No new selection. Reopen labels only after all four runs have recorded their answers, stops, locations, original pixels and score traces. Recheck all maxima and addresses. The outcome is a repeated diagnostic, even when none of the benchmark pages enters the update stream.

Each of the two main collections supplies 128 examples, eight picture questions per example. For each of CJRC and DROP require positive lower 95% limits on both the intact and the intact-minus-erased gains of Interaction over Detached. Also require a positive lower limit on the adjusted gain over Displaced and Whole, no drop in all-eight-correct examples, and a lower limit above −3 points on ordinary text relative to Detached. Reuse the previous 10,000 article or case-heading draws, separately by collection. Keep all other comparisons descriptive. An improvement on this repeated test would warrant new material before deployment. A failure retains the earlier model. Do not infer general comprehension, unseen-script recognition or a cheaper language model from an isolated directional gain.

Run serially on one 4090 D, under 18 GiB allocated and 16 GiB host memory, 60 minutes per GPU step, no swap. Checks use one CPU, 5 GiB, no swap and 90 minutes per step. Keep all original case materials private, including the case records and book art.
