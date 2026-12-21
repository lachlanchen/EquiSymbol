# Four predictions in place of a spelling

[Registered comparison](protocol.md) · [Lean 4.12](../../../research/formal/PrintedAddress.lean) · [Checked dependencies](proof.json) · [Backbone observations](../answer-region/method.md)

“What number is on the bus?” calls for a small area of print. Almost everything in the image, including most of the letters, belongs to the background for this question. A patch over a row of numbers can contain more background than foreground even when the row is the only useful part of the photograph. The reader could point between patch centres if its output coordinates were independent of patch resolution.

## A distribution over visible locations

Each site votes for a rectangle. All four edges of a proposal inherit the same weight. One head produces the log weight and four real values per site using the [Relative network](../regional-evidence/method.md) with the final linear map replaced by a five-output map. Use only the final 1,152 scores, geometry, and within-photograph moments of valid sites. Normalise the weights with softmax over those sites alone. No additional visual or language features are available.

For a site at column $i$ and row $j$ on a grid of width $W$ and height $H$, the proposed centre is
$$
   ((i+\sigma(z_1))/W,(j+\sigma(z_2))/H).
$$
The width is $\sigma(z_3-2)$, the height $\sigma(z_4-3)$. Clip lengths to a minimum of $10^{-4}$ of the corresponding image dimension and clip the rectangle to $[0,1]^2$. These are original page coordinates. No input word boundaries are used.

The reader takes the **lower weighted median of each edge**. Return the axis-aligned crop, rounding the low sides down and high sides up to preserve source pixels. The foreground of this answer is the supplied rectangle, including any background within the rectangle. Return the crop as a glyph packet alongside the ordinary generated answer. After fitting use single-image binary32 CPU logits with one core. Use binary64 to compute probabilities and edge locations. Compare a secondary decoder taking the highest-weight proposal alone, breaking ties by first raster position.

## Why a median?

An edge with predictions $x_i$ and probabilities $p_i$ has cumulative distribution $F$. For annotation $y$, use the continuous ranked probability score
$$
 S(F,y)=\int_0^1(F(t)-1_{\{y\le t\}})^2\,dt
 = \sum_i p_i |x_i-y|-\tfrac12\sum_{i,j}p_i p_j |x_i-x_j|.
$$
At every cut the target is binary. The expected squared score at this cut is the conditional variance plus the square of the forecast error. Subtracting the dispersion matters. If two signs are possible, fitting only the first term can drive both proposals onto one median. The negative term rewards keeping distinct possibilities in proportion to the evidence. This is an application of [proper scoring rules](https://doi.org/10.1198/016214506000001437). [Distributed box regression](https://arxiv.org/abs/2006.04388) also learns uncertainty in spatial bounds. Here the proposals are tied to the reader's visual sites, and the four coordinate distributions are induced by a **single** probability vector. They do not identify a unique joint law.

All integrands are constant between consecutive breakpoints. The formal argument uses finite sums, with weights given by successive distances between breakpoints. It proves the energy identity, the conditional squared-error decomposition, the translation from cut distances to ordinary distances when their tail lengths agree, and the one-sided identity for the dispersion. For the latter sort the atoms. At each atom $j$ add
$$p_j\left(x_j\sum_{i<j}p_i-\sum_{i<j}p_i x_i\right).$$
Equal coordinates contribute zero. Sorting and prefix sums avoid an array of quadratic size. The implementation uses the selected sorting order at ties.

For a median $m$, each cut between $m$ and $y$ costs at least $1/4$. Thus $|m-y|\le 4 S(F,y)$. Shared weights preserve the order of left and right medians, and likewise top and bottom. Let $w,h$ be the positive width and height of the annotated word. For median rectangle $M$ and target $B$,
$$
 1-\mathrm{IoU}(M,B)\le
 \frac{4(S_L+S_R)}{w}+\frac{4(S_T+S_B)}{h}.
$$
The enclosing rectangle bounds the union area from above. Its width minus the intersection width is at most the total horizontal displacement, with the analogous vertical bound. Combining these inequalities proves the result. The factor of four at one cut cannot be reduced when a wrong side retains exactly half the probability. The bound for a particular rectangle can be loose. Outward pixel rounding adds less than two pixels of displacement on each axis. It can increase or decrease overlap. Check the bound on real proposals before rounding and separately score the actual returned pixels.

## Matched learning and checks

Use the final observations from the Ink reader. For each selected training question minimise
$$
 -0.25\log p_k + 4(S_L+S_R)+8(S_T+S_B),
$$
where $k$ is the patch containing the centre of the target box, assigning an exact boundary to the right or lower patch. The higher vertical weight reflects the short height of ordinary lines of print. Compare an identical network and centre loss with dispersion set to zero. Both start with the same random state, including construction of the old scalar output before replacement. Fit the Relative Cost patch control on the exact same source observations and rectangular foreground with the same [price rule](../regional-evidence/method.md). For all three use that study's 14-epoch AdamW schedule with seed 1200436, one GPU, equal per-question weight and terminal parameters. Use its original VizWiz checkpoint for the transfer comparison. No area is predicted from the text of the reply. The constant comparator uses the four lower medians of normalised training edges with uniform weights. No other source is introduced at inference.

Use the printed and exchanged views. Report the preregistered strata and disjoint-pair control as well as an exploratory breakdown for words shorter in height than one patch of the original image. For a mask with several components use the pixel centroid for the centre check. For a rectangle this gives the midpoint. Score the full foreground against the target, including any non-word portion of the crop. Evaluate exact spelling by the same Unicode rule used for eligibility. Give the TextVQA agreement as a separate quantity. Use the previous visual packet decoder. Evaluate the conditional claim about the energy term against the absolute-distance fit, regardless of how either compares with patch masks. No original test image or independent character transcript is supplied to the model.
