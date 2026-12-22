# A shared visual field for questions and proposed answers

[Study](protocol.md) · [Derivation and Lean statements](theory.md) · [Photos, training and test edition](../bilingual-evidence/edition.md) · [Unadapted measurements](../bilingual-evidence/method.md)

A question can describe red lettering, position or function. An answer can resemble the lettering itself. Both must tell the reader where to look on the same photograph. We learn a location model using these two cues separately, and test the operation for combining them **without fitting a joint decision head**. The question-only model takes two pictures. The answer-aware reader takes the same photograph and the marks that an existing writer has just made. The model can output new glyphs by lifting pixels directly from the original grid.

## Photographs and glyphs

Use all training requests with valid rectangles and printable question images, except exact decoded test photos. Flatten the four attested corners to a horizontal bounding rectangle and clip to the image edges. Test the region against the original quadrilateral at evaluation. A missing answer strip removes the answer cue and its two losses on that request. Retain valid question and image training there. Record all such cases. Reject a damaged source release.

Scale the whole image isotropically into a 640 square. Retain a centred grey plane at that resolution and two signed colour differences (OpenCV RGB to YCrCb, offset by 128) at one quarter resolution in each direction. Use mid-grey and neutral chroma on the surround. Keep the true four edges of the photograph within the square. A location is eligible if its eight-pixel square has positive area within those edges. The input for an unusually large photo uses the [same 32-megapixel view](../bilingual-evidence/method.md). Always return original pixels.

Use only the anonymous glyphs of the unaugmented question, without an instruction. Place the greyscale cells in sequence, vertically centred, trim the outer paper at level 238 and resample to height 28 and width 376, with two pixels of white above and below and four on each side. Split at columns 128 and 256. The three contiguous parts occupy three successive slots. Use one more slot for the unlabelled answer glyphs, with the earlier [word aperture](../../../equisymbol/visual_dialogue/glyph_query.py) (32 by 128 including border). The photographed writing can have different shapes and spacing. The training answer is rendered from the original string. The issued cue comes only from the authenticated visible packet's cells. Neither the spelling nor a predicted confidence is an input to the new field. When the strip has no ink its extra logit is zero.

## Shared geometry

Initialise the earlier [detector and matcher](../../../equisymbol/visual_dialogue/word_vision.py) from the final TextOCR-based visual fits. Omit the spelling head of the matcher. Initialise other layers from scratch. All retained weights are trainable. The photograph pyramid has four levels with a common 96-channel lateral projection. Concatenate the merged stride-four feature, all five detector channels and two colour channels. A strided projection with residual layers forms an 80 by 80 grid of 128-channel features. Append the two normalised coordinates and squares, producing a common feature for each location. A single head returns a blank logit $u$ and four box parameters per site, shared by all conditions.

Predict a centre displaced up to eight cells from the site centre by a scaled hyperbolic tangent and spans of $12\exp(w)$ and $4\exp(h)$ cells with the logs limited to $[-4,4]$. Supervise these unclipped rectangles. At issuance clip to the image, force a minimum of one original pixel on each axis and round outwards. Every eligible site gives a reading, even for an unseen mark or a poor rectangle.

Inside each predicted rectangle sample five locations along its longer axis, at 0, ±0.18 and ±0.36 of the predicted extent from its centre. Read a 32-channel projection of the stride-four feature there by bilinear interpolation, with zero padding. Treat the sampling coordinates as fixed on the backward pass. Use the local samples, grid feature and predicted log spans to produce two normalised 128-dimensional keys per location. This operation lets a candidate for a long name integrate its parts before it competes with a shorter neighbour. Unlike the previous proposal search, it drops no sites on the basis of a detector score.

## Conditional fields

The same visual strip encoder sees each of the four slots. Use its full and ordered substrip representations, concatenating the three question slots before the question projection. Each cue has a separate two-layer projection with layer normalisation, SiLU, 0.1 dropout at training and final unit normalisation. With $f_i,g_i$ the two image keys and $a,b$ the strip directions, use
$$
q_i = u_i + 16 f_i^\top a,\qquad y_i=u_i+20 g_i^\top b.
$$
A featureless strip adds nothing. The blank estimate is shared by construction. Its accuracy and the errors of cue-dependent terms are empirical questions. Deploy either cue without executing the other cue branch. Use a shared stem for all conditions on each evaluation image.

## Predictive loss and training

Give site $i$ target probability $t_i$ proportional to the value of a Gaussian at its centre, centred at the answer with standard deviations of 0.09 times each target side, clipped to 0.5–3 cells. Normalise over eligible sites. Write $H(t,z)$ for cross entropy against the spatial softmax of $z$. The box term $R$ averages over $t$ the sum of one minus intersection over union, squared centre distance divided by the enclosing rectangle's squared diagonal, and 0.25 times the sum of absolute log-span errors. Write $C_f$ and $C_g$ for the batch cross entropies of the latent predictions. Each uses the normalised mean key under $t$ as the query for its own strip among all observed strips in the minibatch. Equal rendered bytes share the target mass uniformly. Use the same dot-product scales as the corresponding fields. This constraint aims to prevent a network from relying solely on memorable images. It predicts strip representations using known training locations. No target position is supplied at test time.

$$
\mathcal L=0.4H(t,u)+H(t,q)+H(t,y)+4R+0.12 C_f+0.25 C_g.
$$

Average each term over the examples for which its target exists. Use a random isotropic shrink by a factor in [0.80,1] and independent uniform translations within the spare square. Transform the targets with the image. Use luminance contrast in [0.75,1.25], an additive level in [−18,18] and polarity reversal with probability 0.08. No reflection of the writing. Use no random transformation in evaluation.

Train for 24 passes. Use independent complete permutations from PCG64 with seed 1200457, appending a uniform sample without replacement to complete each final batch. Initialise PyTorch with the same seed. Use batches of 24 on one RTX 4090 D. Test 16 discarded steps before fitting and restart from the original weights. If the trial exhausts the 94% allocator ceiling, use batches of 16 at the same number of passes, recording the failed trial. Keep the observations on the card. Use fused AdamW with moment coefficients 0.9 and 0.98, epsilon $10^{-8}$, weight decay 0.02 and global gradient norm clipping at 5. Peak rates are 0.00024 on the detector and strip encoder and 0.0012 elsewhere. Increase linearly from 2% to peak over the first 5.5% of updates, then use a cosine ending at 2.5%. Use bfloat16 autocast with float32 parameters, scores, geometry, losses and optimiser states. Save only the final moving average for decisions, including floating batch statistics with retention 0.995 per update. No development-set selection.

## Issuing the answer

At test time compute all fields with the same terminal float32 weights. Score the original and exchanged answer and the original and exchanged question, reusing photograph features. Form the two combinations of each pair of logits as specified in the [registration](protocol.md). For the comparison with the foundation model use the earlier affinity $L$ between each emitted rectangle and the distribution of possible boxes from the original first answer step. Evaluate the [same kernel](../../../equisymbol/visual_dialogue/search_ink.py) in double precision. Use $u+1.35\log L$ as the question map in this comparison.

Emit the first maximum in raster order, ignoring ineligible padding cells. Retain the scores and original rectangle for each eligible index, both cue hashes, masks and all chosen pixels by address and digest. Verify the returned pixels before joining answers. For each of the two primary combinations record whether the two endpoint maps have the same unique winner. Give half the smaller winning margin when they do. These certificates describe interpolation between the actual recorded endpoint fields in real arithmetic. They give no control over rerunning the network on another device.

Run the [registered comparisons](protocol.md) on the complete set after verifying both experiments. Publish the training weights with the independent image-and-question path whichever way the result goes. Check a local CPU installation on the first request of the first 16 distinct photographs in test order with complete pixel replay, measured latency and maximum memory. Keep the pretrained path separately accessible. Measure the full parameter count of each deployed model including any backbone. Do not interpret a single facility such as pointing at low cost as an acceleration of general language modelling.
