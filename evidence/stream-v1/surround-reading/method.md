# Reading at the scale of an object and the scale of a letter

[Experiment](protocol.md) · [Original vocabulary and regions](../word-binding/method.md) · [Frozen visual model](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)

The older selector sees small regions of print in detail. Give it a second view with lower spatial resolution, trained separately from our reading data. The question is whether the coarse features help it choose **which** detail to return. Joint modelling of print and surrounding objects is well established in [scene reading](https://arxiv.org/abs/2007.12146). Here the assignment of the surroundings to the exact candidate is the experimental variable.

## A local estimate

Compress the full RGB field to 448 by 448 pixels by area interpolation and scale each channel with the ImageNet mean and standard deviation. Use the last 32 by 32 patch field of [DINOv2-S/14](https://arxiv.org/abs/2304.07193), omitting the class symbol. Standardise each 384-vector across coordinates with a variance floor added at $10^{-6}$. No second spatial pass or language representation is used. The unit-square proposal edges use the same binary16 storage as the earlier observations. For each patch measure the exact fractional area $h_p$ covered by the proposal in those coordinates. Keep all patches with positive area and every patch with positive intersection with a rectangular neighbourhood obtained by expanding each edge by at least two patch widths and at least half the span on that axis. The boundary clips the neighbourhood. A degenerate proposal uses the patch containing its centre with unit coverage.

Write $x_p$ for one feature coordinate at patch $p$. Suppose the patch can be represented locally as $x_p=b+h_p d+\epsilon_p$. The relation is motivated by [mixtures of spectra](https://arxiv.org/abs/1202.6294). The real transformer already mixes information across the scene. A patch is not known to be a linear mixture, the word rectangle contains spaces and the detector can miss. The assumption gives a testable estimator. For unit penalty on contrast, minimise the sum of squared residuals plus $d^2$. With bars for averages over the neighbourhood, compute

$$
V=\sum_p(h_p-\bar h)^2,\qquad
\hat d=\frac{\sum_p(h_p-\bar h)x_p}{1+V},\qquad
\hat b=\bar x-\bar h\hat d .
$$

Weights on the second channel sum to zero. This reflects the cancellation of uniform stimulation in an idealised [centre–surround receptive field](https://www.cns.nyu.edu/~david/courses/perception/lecturenotes/ganglion/ganglion.html). No fit to biological responses is implied. Unit penalty has a concrete interpretation. Among linear estimates invariant to $b$, it gives the smallest worst-case error over $d^2+\sum_p\epsilon_p^2\le 1$. When $V$ vanishes no such estimator can recover contrast. The risk bound concerns contrast estimation. Whether the true patches or the decision problem benefit is an empirical question.

Stack the two vectors $\hat b,\hat d$ as the additional visual input for Separation. Write $C$ for the average weighted by $h$, $R$ for the average weighted by $1-h$ on the neighbourhood, with $R=C$ when no background remains. Difference uses $R,C-R$. Interior, Neighbourhood and Photograph put $C$, $\bar x$ and the whole-field mean, respectively, in the first channel and zero in the second. Marks zeros both. On a fully covered foreground and separate background, the fitted contrast is shrunk by $V/(1+V)$. For a mixed foreground the two nonzero-channel conditions still use exactly the same support. The rotated condition keeps proposal coordinates in place and reverses both spatial axes of the final feature map before applying the same calculation. Retain the projected pairs at binary16 precision. Training and evaluation keep the same full precision patch arithmetic with matrix acceleration as in the original selector. The vision transformer itself is frozen.

## Learning

For each proposal, reuse the 160-dimensional intermediate word and question representations $t_i,q$ of the original [selector](../../../equisymbol/visual_dialogue/word_binding.py). For stacked appearance $x_i$, let $v_i=W x_i$ and $a=\tanh(Q q)$. Replace $t_i$ before computing role energies by

$$
t_i+\operatorname{drop}_{0.15}\{ B\,\operatorname{GELU}(A[v_i,v_i\odot a])\}.
$$

Each map has 160 output coordinates. Use a bias for $Q$ only. Drop 15% of input coordinates to $W$ independently during fitting. A zero observation contributes exactly zero even after optimisation. Keep the original geometry, four optional roles, normalised partition function, target assignment, per-question weights, batches, optimiser, warmup and decay of the Selection method. All selector weights including these maps are learned together. Repeat from the same random state for all six conditions within each seed. Check both the initial state and end generator state. The detector, paired eye, spelling projection and image transformer remain fixed. All conditional choices see the same original pixels. Time the first seed binding an answer and writing the crop on both public images and the 159 pairs. A second question can retain the scene and all proposals. Do not use a previous answer to change the selector.
