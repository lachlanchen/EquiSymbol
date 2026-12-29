# Which visual information can a change of frame remove?

A paragraph shifted within a larger sheet of paper still asks for the same words. The absolute location of the answer moves. We want invariance of the reading and covariance of the addresses. Giving only the first guarantee could leave the model quoting from a different part of the page.

The [Lean file](../../../research/formal/PaperMargin.lean) proves both geometric statements and the precise limitation of the input representation. It works over integer pixel coordinates. Fourteen declarations were [checked](kernel.json) with Lean 4.12. The proof concerns the discrete algorithm. It does not verify the Python or GPU implementation.

## An exact condition on what can be learned

Apply the luminance map in [the camera](../../../equisymbol/paper_margin.py). Keep levels below 224, replace the rest by white and extend the page by white. Work on a nonempty bounded support. The left, right, top and bottom edges each require a witness pixel. No assumption about letters, connected components or line count is needed.

Two thresholded images give exactly the same canonical input **if and only if** they are translates. One direction follows by applying containment at the four witnesses in both directions. This determines the displacement of every edge. The canonical view translates the bounding rectangle into an eight-pixel halo on each side, so it is identical for the two images. Conversely, evaluating equal canonical images at the translated coordinates of any original pixel gives equality of the two thresholded images there. Their displacement is the difference of the two bounding origins.

In particular, a function of the original page with values in a nonempty output space factors through this representation precisely when it agrees on every such pair. The converse uses a representative of each occupied visual state. This is an information statement. It guarantees neither that a fixed neural network can approximate the induced function nor that training will discover it. A question about the colour of the ink or how far the first line sits from the edge can violate the condition.

## Returning the marks

The proof covers an arbitrary deterministic predictor of an ordered list of rectangles on the canonical canvas. Projecting each rectangle back and clipping translates the entire list exactly. Rejection of a box lying in virtual paper is the same in both frames. Tightening either horizontal end using the extreme occupied columns plus one pixel of tolerance commutes with translation. Equal **raw colours** in the corresponding interior are additionally necessary for identical answer pixels. They hold for the added border in this experiment.

For an unchanged rectangle proposal, the same proof shows that tightening preserves every pixel of grey below 224. An unoccupied box is unchanged. Consequently every pixel of grey below 168 covered anywhere by a chosen list remains covered, and no new one is introduced. The argument applies row by row, even if rectangles overlap. Crop alone can move the midpoint and improve the location score while providing precisely the same dark strokes. This is why the [comparison](protocol.md) also scores the foreground separately.

The fixed grid has its own camera. The invariance applies only when both images take the adaptive route, fall within the resource and size limits, and the canonical prediction is deterministic. A dark border, a new page heading, a different compression or resampling of the interior can change the support. The margin experiment tests no robustness claim for those transformations.
