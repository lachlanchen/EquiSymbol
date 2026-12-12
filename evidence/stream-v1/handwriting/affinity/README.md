# Retaining the old visual language while comparing handwriting

The writer can use a new measure of resemblance without changing the learned meaning of an image in its language layers. Across **2,270** requests on previously scored NCCU calligraphy, changing only this comparison raised correct responses from **1,178 to 1,918**. The difference was 32.6 percentage points (paired 95% interval 29.1 to 36.2). It retained 637 of 800 complete modified reading answers, five fewer than the original writer. The lower interval limit on this comparison only just met the registered two-point tolerance.

An earlier [full replacement](../results.md) produced 69 more correct calligraphy answers than the new method and three fewer whole reading answers. Its reading interval missed the tolerance. The present intervention reuses the original 264,864-weight reader and adds the second 264,864-weight reader. The latter contributes **only** the weights for retrieving earlier visual neighbours. The first supplies the token embedding, the content of those neighbours and the feedback when writing a new image. Language model, picture gate and prior updates, local action alphabet and decoder are unchanged. No additional fitting took place. The second reader adds both memory and computation.

| Request | n | Original | Full replacement | Comparison only | Change from original in percentage points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calligraphy | 2,270 | 1,178 | 1,987 | 1,918 | 29.07 to 36.17 |
| Japanese, different hand | 980 | 385 | 461 | 456 | 4.69 to 9.69 |
| Japanese, exchanged values | 980 | 382 | 453 | 459 | 5.31 to 10.41 |
| Japanese, identical key | 980 | 980 | 980 | 979 | −0.31 to 0 |
| Japanese, reordered | 980 | 385 | 466 | 448 | 3.98 to 8.78 |
| One historical form | 256 | 256 | 256 | 256 | 0 to 0 |
| One form, exchanged | 256 | 256 | 256 | 256 | 0 to 0 |
| Ordered pair | 256 | 256 | 256 | 256 | 0 to 0 |
| Opposite order | 256 | 256 | 256 | 256 | 0 to 0 |
| Exchanged pair | 256 | 256 | 255 | 256 | 0 to 0 |
| Modified reading, whole | 800 | 642 | 634 | 637 | −1.905 to 0.76 |
| Modified reading, partial | 800 | 326 | 330 | 326 | −0.87 to 0.84 |

All comparisons reuse scored cases. This is a check for regressions following a known failure. It cannot establish the gain on a new collection. The change passed the [predefined checks](plan.md) but does not improve every class. Among 9,070 requests the new writer stopped naturally 9,053 times. It returned the original sequence on 7,007 requests. The [sealed run](freeze.json) took 46.14 seconds on an RTX 4090 D, including both descriptors. The [recount](result.json) gives gains, losses and intervals relative to each model.

## One anonymous picture

A request for one historical picture supplies several candidate images. **None** of the 9,070 cases tested the absence of a predecessor. A [separate check](single.md) used the first 32 original handwritten images, each alone with the same instruction. The public interfaces agreed on every field, probability, action and ending, including a control hiding the first image's features. Both wrote only the input picture and stopped on all 32 visible cases. Opening the encoded result recovered every pixel. The [verification](single.json) supports an optional comparison mode for the [writer](../../../../radial/stream_affinity.py). The instruction supplies the desired operation. Faithful return of an unencoded drawing does not show that its reading is known.
