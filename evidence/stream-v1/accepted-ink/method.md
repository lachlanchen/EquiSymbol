# Predicting the value of a region

[Hypotheses and endpoints](protocol.md) · [Activation and decision guarantee](theory.md) · [Labels and source eligibility](../conditional-ink/method.md)

The existing reader receives the photograph and a printed question. At each eligible position it gives an image logit, the contribution made by the printed question and a rectangle in original pixels. Hold this network fixed. On the original training photographs compare each predicted rectangle to the actual annotated quadrilateral, including the orientation of the lettering. Give it a one if the area of intersection is at least half the area of the joint convex hull. Retain all zeros. More than one location may receive a one. Do not present an answer image, use a transcript or use test scores in this learning step. Use all 19,362 training inputs in their recorded order. Run the field in full precision, 24 at a time, without perturbations. Test only on the previously specified held fields.

## A local network with a global reference

Work on the same 80 by 80 grid. Set unoccupied sites to zero, and keep a validity plane. For each occupied site include the following observations.

* Two grid coordinates and the two predicted centre coordinates in the original image, each centred and doubled. Include relative widths and heights, their natural logarithms divided by six and the log of the pixel aspect ratio divided by six. Include the two displacements from the grid location in the picture to the centre in units of the returned width and height.
* The image, question contribution and summed logits. Subtract separately the highest logit and the log partition from the sum. Include the exponential of the latter difference and its square root. Broadcast the entropy, highest logit, largest probability and top two logit difference. Divide logits, logit differences and entropy by ten. Include also the image logit minus its maximum, divided by ten.

These 24 channels include the validity plane. Clip them at ±6 and store in binary16. Use binary32 calculations for learning. Apply one pointwise layer and two successive square 3 by 3 convolutions with padding one. Each gives 32 features and uses SiLU. Project the last features to one scalar per location with an initially zero pointwise layer. All four layers have biases. Add this correction to the clipped sum-minus-peak channel multiplied by ten, with a starting offset of −0.5. Disregard invalid locations at output. The 19,329 new parameters accept both English and Chinese requests through exactly the same circuit.

## Losses

Let $z_i$ denote the resulting logit, $h_i$ the hit flag, $m$ the total number of hits, and $Z=1+\sum_i \exp(z_i)$. The reference has logit zero and weight one half. Use

$$
 L= (m+1/2)\log Z - \sum_i h_i z_i.
$$

The normalised control divides by $m+1/2$ before averaging. The independent binary control sums $\log(1+\exp z_i)-h_i z_i$ over the same sites. Average over questions in the batch. All conditions can see the same local and global features. The only training difference is the score applied to the outputs. Each condition is a separate reader. Deployment requires only one set of weights.

## Schedule

Use the same PyTorch CPU seed 1200462 for all initialisations and PCG64 seed 1200463 for independent epoch permutations, shared by the three losses. Make 12 passes in batches of 64, retaining the last short batch. Use AdamW with betas 0.9 and 0.98, weight decay 0.01, epsilon 1e−8. Warm up linearly through the first 150 steps to 0.001, then decay with a half cosine to 0.00005. Clip the total gradient norm to one. Fail closed on nonfinite updates or missing cases. Use only the last weight state. All estimates are conditional on the one shared initialisation and the original training history.

## Output policy

Retain all original rectangles even when their softmax weight is near zero. On ties, take the earlier raster position. A strict positive logit offers the best location in optional mode. Otherwise issue no glyph. Forced mode returns the best crop even for a nonpositive logit. Retain the original pixels of all forced returns. Resolve both modes without a spelling check, and report the exact occurrence and cost of disagreement with the annotation. For the prior and overlap controls use the registered integer masses, comparing twice the support to the total for the optional decision. Test the exchange control with only the donor question changed.
