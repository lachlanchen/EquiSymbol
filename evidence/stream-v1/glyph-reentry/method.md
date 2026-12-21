# Reading a reply back into the photograph

[Registered design](protocol.md) · [Information test](value.md) · [Network](../../../equisymbol/visual_dialogue/word_vision.py) · [Training](../../../research/glyph_reentry/train.py)

A written answer gives the eye a second stimulus. A small region of the original can now be compared with the marks of the reply, including the internal arrangement of the letters. We keep the first answer fixed. An error in that answer can return the eye to the wrong place.

## Two scales of observation

**Page.** Preserve aspect on a 640-pixel square of grey, with bilinear enlargement or area reduction and mid-grey margins. The detector predicts a centre, two offsets within its cell and two log spans. The stride is four pixels. Learn feature maps of widths 64, 128, 192 and 320 with two, two, three and two residual blocks respectively. Project each to 96 channels and add the coarser field after successive twofold expansions and convolutions. The one-channel centre score at each cell follows the [objects-as-points](https://arxiv.org/abs/1904.07850) construction. A positive occurs at the cell containing an annotated centre. Use focal exponent two and reduce negative weight by $(1-G)^4$, with $G$ the maximum elliptical Gaussian over the surrounding $7\times7$ windows. Its spread in each axis is 0.145 times the span in cells, clipped to $[0.52,1.9]$. Keep all sizes and offsets if centres share a cell. Average the centre loss per positive cell. Add twice the mean intersection-over-union loss, half the smooth absolute log-span loss with transition 0.2, and 0.6 times the within-cell absolute offset error, summing coordinates. During fitting apply random rescaling, translations and horizontal reflection to both images and rectangles. Transform contrast, polarity and illumination and add noise. [Exact objectives](../../../research/glyph_reentry/objective.py)

**Word.** Resample the original rectangle to $32\times128$ grey points. To query it, assemble the glyphs horizontally with common vertical centre. Trim the outside white field, preserve everything inside, fit the result to $28\times120$ and surround it with two white rows and four white columns on each side. No aspect measurement, label, code, photograph position or question enters the comparison. The two views share convolutional weights. Use both scaled intensity and locally standardised intensity, a 48-channel entry convolution, and residual stages of widths 80, 128, 192 and 256. Final height one and width 32. Two self-attention blocks mix the 32 columns, each with its own learned position vector. Average the columns and project to 256 dimensions. In parallel, pool adjacent columns in pairs and project each pair to 32 dimensions. Concatenate the 16 results. Normalise the whole and local paths separately, concatenate and divide by $\sqrt{2}$, giving one unit vector of width 768.

Draw a printed query from the normalised, original and upper-case training spellings with equal probability. Perturb sampling windows and contrast independently. Compare every photograph to every glyph query in a batch using 24 times the dot product. In each direction take the negative log softmax mass summed over **all** matches to the same normalised spelling. Average over rows and directions. This forces a prediction across the change in presentation. It is a supervised, contrastive objective with explicit alternatives. Add half the cross-entropy for the first 16 positions on both views. This auxiliary task uses 36 case-folded letters or digits, an other class and end. After the true end the remaining slots are unscored. A learned projection into 37 dimensions meets a fixed unit regular simplex. This geometry gives the same class distances and covers every centred vector of 38 logits. It saves only one projection column per input dimension. No class readout is taken at inference.

## Optimisation

Use only the private training tensors in the [enrollment](protocol.md), once per epoch in a random permutation with a separate random sample to complete the final batch. Seed 1200439. Use 24 epochs for each model and batches of 16 pages or 448 paired word observations. Use AdamW with moments 0.9 and 0.98, decay 0.02, gradient clipping at norm five, BF16 matrix arithmetic and FP32 master parameters. Rise linearly from 2% to peak learning rate in 5.5% of training and decay by cosine to 2.5% of peak. The peaks are 0.0018 and 0.00125 respectively. Include batch-normalisation buffers in the exponential moving average of decay 0.995. Only the terminal average goes to evaluation. Discard the first 16-step hardware check on each model and restart both from the original seed.

## A common bank of physical replies

Observe the photo at 416, 640 and 1,280 pixels on the long side. Within each scale take the strongest 384 or fewer local maxima in a three-by-three field with centres inside the photograph. Threshold-free selection keeps the maximum even when every response is weak. Sort by decreasing centre confidence, then increasing scale and raster index. Map the rectangles back to the original, clip to its edges and round to nearest integer. Discard zero-area regions. Greedily suppress later candidates with intersection over union greater than 0.45, retaining at most 96. The fallback if none survive is the entire image. The output crop is always from the original. All five readers have this same bank.

For rectangle $j$ let $b_j$ be its sigmoid centre response. For a query strip $g$, let $v_g$ and $v_j$ be the unit vectors above. The same-page evidence from the first decision is a discrete distribution of rectangles $i$ with weights $p_i$ from the [four-edge reader](../printed-address/method.md). In each coordinate let $x$ denote centre and $w$ span, both in fractions of the original side. Use
$$
D_{ij}=\sum_{\text{axes}}
\left(\frac{2|x_i-x_j|}{w_i+w_j+0.04}+
0.45\left|\log\frac{w_i+0.012}{w_j+0.012}\right|\right),\qquad
L_j = 10^{-3} + \sum_i p_i \exp(-2D_{ij}).
$$
The combined reader takes the first maximiser of
$$
 1.5\log \max(b_j,10^{-8}) + 1.35\log L_j + 16\, v_g^\top v_j .
$$
The exponents set the relative influence of the three measurements. They are fixed before fitting. Map drops the final term, Reply drops the middle term, Image drops both and Transferred switches the final strip as specified in the registration. Missing or blank queries contribute zero. Supply the direct name without a map for the separate search test. Compute the final scalar scores in binary64 from FP32 inference. Keep the entire search free of text recognition. Use native query glyphs for typed names and the original answer packets for replies, including incomplete answers.
