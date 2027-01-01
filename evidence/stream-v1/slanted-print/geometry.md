# Which pixels belong to a straightened line?

[Study](protocol.md) · [Browser operator](../../../equisymbol/slanted_print/incline.js) · [Proofs](../../../research/formal/InclinedPrint.lean) · [Lean audit](kernel.json)

## Estimating a slope without reading an answer

We estimate one signed displacement *d* in rows between the left and right edge. We work on the same thresholded intensity plane that the reader uses to find lines. At horizontal position *x* on an image of width *w*, set

$$
s_d(x)=\\left\\lfloor d x/(w-1)+1/2\\right\\rfloor - \\min(d,0).
$$

A dark sample at *y* votes in rows *y + s* and *y + s + 1*. Score the displacement by summing the squared votes across rows. This is a smoothed version of a [projection profile](https://tpgit.github.io/UnOfficialLeptDocs/leptonica/skew-measurement.html). Expanding the square explains why it rewards aligned writing. Each ordered pair of samples contributes 2 when projected to the same row, 1 at a distance of one row and zero otherwise. For *n* samples the score is at most twice the square of *n*. All samples on one projected line attain the bound. A page usually has many lines. Neither a unique optimum nor correct recognition follows from the bound.

Even columns propose a displacement. We search within 0.16 × (*w* − 1), with stride the nearest integer to *w*/280, at least one. Around the best three samples we try all intermediate integer displacements one stride in each direction. Odd columns test the selected hypothesis. Both groups must improve their own squared score by at least 4.5% and the proposed displacement must span at least three rows. Adjacent columns are correlated. This is a stability check without a significance interpretation. Testing a displacement requires work proportional to the retained samples plus the height of the padded histogram. The implementation visits the original pixels twice, retains at most 32,768 samples from each group and tests fewer than 400 displacements at the supported widths. Small, thin, oversized or sparsely marked images bypass correction. A diagram, rule line or watermark can dominate the projection.

## Returning a glyph in the original picture

Within a column, send *y* to *y + s*. The height increases by the absolute displacement. No two pixels share an address. Subtraction recovers each original row, including at the upper and lower edges. Zero fill sits outside the shifted column. There is no claim of reversing the camera optics or undoing the resampling used to make the test input.

For a recognized rectangle with half-open rows [*a*, *b*), let *lo*, *hi* denote the minimum and maximum shifts **among its columns**. Monotonicity puts the extrema at the two ends. The original envelope is

$$
[\\max(0,a-\\mathrm{hi}),\\,\\min(h,b-\\mathrm{lo})).
$$

It contains every original pixel landing inside the rectangle. Before clipping, no smaller enclosing interval works for the whole inverse strip. When a separator proposed by the line reader falls entirely in padding, the browser keeps the closest real row and records the event. A proposed letter with an empty inverse image is an input failure. We keep the input pixels and the model's reading in separate layers. The reader can still take part of another letter, lose part of the intended one or choose a different answer entirely.

The nine Lean results concern integer shifts, bounds, finite scores and the input envelope. They do not verify the JavaScript runtime. The [fixtures](../../../tests/test_slanted_print.py) compare the implementation with direct pixel enumeration over all rectangles on five small grids, including padding at both edges and opposite displacement signs. An image with contradictory directions on alternate columns tests the confirmation rule.

```sh
python research/check_stream_theory.py InclinedPrint
python -m pytest -q tests/test_slanted_print.py
```
