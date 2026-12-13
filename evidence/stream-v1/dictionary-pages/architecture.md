# From a word image to a cited region

[Internal page selection](internal.md) · [Measurement rules](learning.md) · [Fixed schedule](schedule.json) · [Pixels and clipping](../../../radial/stream_entry_pixels.py) · [Neural layers](../../../radial/stream_entry_vision.py)

A page and a question have different jobs. The page determines the set of regions that can be cited. The question identifies one of those regions. Its answer can be read, changed and sent on in the same visual format as the question. No character prediction is needed to reconstruct a cited region.

The page locator uses 509,449 trainable parameters. It shrinks a scan to 640 × 1,024, looks across both lanes and scores 256 possible first-line centers. Each center predicts eight coordinates for the two rectangles. Peaks also compete with their nearest neighbors. At most 24 survive. A missing row here cannot be recovered by a better word matcher.

The matcher sees only first-line ink and a second image, both normalized to 160 × 32. The same visual network serves scans, typeset words and concatenated glyphs. Each branch predicts a 256-dimensional normalized shape and letter distributions at 18 positions. The training [corpus](teaching.json) includes eight views of each actual scan and ten additional printings per word from the internal fitting split. A repeated word can be a second valid match in the contrastive loss.

Let $p_{ic}$ and $q_{ic}$ be predicted probabilities of letter $c$ at position $i$ in the two images. Exclude blank from the following sums. The agreement score

$$B = \frac{2\sum_{i,c}\sqrt{p_{ic}q_{ic}}}{\sum_{i,c}(p_{ic}+q_{ic})}$$

is bounded by one, since $2\sqrt{ab}\leq a+b$ pointwise. With positive total letter mass, the gap to one equals the squared Euclidean distance between the square-root vectors divided by their combined squared norms. A floor for the denominator and the square roots prevents undefined values for extreme network outputs. This measure discounts common blank padding and retains uncertainty between letters. The paired score uses 0.55 times the shape cosine plus 0.45 times this agreement. The controls score either component alone and compare normalized image intensities directly.

Both heads start from the same 27 orthonormal sign directions. Training can change the free projection. The balanced projection regenerates the directions mathematically on load. This removes 3,456 trainable scalars from the matcher (1,091,304 to 1,087,848), or **0.216% of the combined system**. It still uses the same 128 feature channels and stores the working matrix in memory. Parameter counts alone give no evidence of an improvement in reading.

The selected region is cut out of the original image. A projection-based pass estimates line and stroke-group boundaries and partitions the whole rectangle, including blank and transparent pixels. A touching word may occupy several groups and one letter may split. The layout in the answer record and the anonymous glyphs together must reconstruct every pixel. No stamp in a dictionary or modern spelling of an unknown figure is inferred from fidelity alone.
