# From a line image to unit intervals

An independent detector can fire on two adjacent sites when a centre falls between them. It can also leave neither site above threshold. We treat the reading position as a continuous quantity during learning. Use sites at pixel coordinates 1.5, 5.5, and so on, measuring horizontal coordinates of pixel centres from zero. A printed centre $x$ with $t=(x-1.5)/4$ assigns masses $1-(t-\lfloor t\rfloor)$ and $t-\lfloor t\rfloor$ to the adjacent indices. Training advances are at least eight pixels. There are no location conflicts between different glyphs.

## Measurement

Let $p_i$ be the sigmoid of the location logit, $y_i$ the target mass and $D_i=\sum_{k\le i}(p_k-y_k)$. The density objective uses binary cross entropy with fractional targets, averaged over all sites and multiplied by 8. Learn a distribution over the optical keys and one over widths using weights $y_i$, adding their mean negative log likelihood per true mark with coefficients 1 and 0.35. Flow adds $0.5$ times the mean of $D_i^2$ and $2$ times the mean of $(D_i-D_{i-8})^2$, taking the prefix before the line as zero. The independent Point condition retains the original location, phase, width and direction losses. Predicted weights and all supervision are local to one physical line. No character identity head is added to the language reader.

For a scanned line let $S=\sum p_i$, let $N=\lfloor S+1/2\rfloor$, and suppress the line if $N=0$. Put $b_i=(N/S)\sum_{k\le i}p_k$, with $b_{-1}=0$. Slot $j$ for $0\le j<N$ takes the amount

$$A_{ji}=\max(0,\min(b_i,j+1)-\max(b_{i-1},j)).$$

Each row sums to one. Its centre is the weighted mean of the site coordinates and its width is the weighted mean of the expected widths. Apply the same average to normalized visual queries before taking the cosine classifier. Keep nearest legal centre coordinates in order if rounding would collapse two neighbours. Pass those sites to the usual cut algorithm, and lift the resulting image regions to the source. The reader sees only the predicted vectors and question. It never sees an advance annotation.

The experiment uses original grid handling for the ordinary 1,024-wide 32-pixel presentation. This automatic dimension test can mistake a photograph for a prepared grid. We report the selected path. The additional font is AR PL UMing CN at 25 pixels, with Noto Serif CJK TC as fallback. It is absent from the new training charts. Other exposures to the same typeface are possible. The purpose is to measure transfer across presentation on the same articles, with no claim about human reading speed or the perceptual process in the brain.
