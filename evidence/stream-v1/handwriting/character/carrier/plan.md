# Returning an unlisted mark through a character classifier

A handwriting label discards variation between two specimens. Blocked
readings and unfamiliar characters still need a way out. The existing
image stream can carry them as separate cells. Can a **single native
activation** carry an untouched picture and an editable hypothesis
through the same symbol layer, even when that hypothesis is wrong?

Use the [frozen classifier](../calibration.md), its class order, detector,
calibration and score scale. Keep the [two CPU projections](../memory/plan.md)
separate until parity has been checked. Use the smaller implementation
only if it passes its comparison. Make no change to model weights, input
normalization or class membership.

## Fixed representation

Reserve the first 24,956 orthogonal directions of the 65,536-coordinate
field for learned scores. Use the remaining directions for a lossless
raster with dimensions, physical channel order, model identity, detector
output, checksums and an explicit flag for a user edit. Never supply a
reference, transcription, filename, page or inferred class in this part.
Use a signed integer Walsh transform with an implicit scale. Round each
logit to the nearest multiple of 2⁻³⁶. Keep the actual activation
available, including an exact inverse and a direct edit within it. Preserve
all RGBA bytes, including RGB under transparent pixels. Use additional
blocks when needed. Reject overlarge inputs before allocating a field.
A file format may transmit a lossless coefficient representation. Describe
the costs of sending, storing, expanding and using it separately.

## Evaluation

Replay the same 7,020 real handwriting images and their frozen original
answers. This measures implementation, carries no new independent
recognition score, and uses no labels for fitting. For **every** input
discard any side information, invert the activation, read it again from
the serialized form, and compare dimensions, raw bytes, stable top five,
selective decision, confidence and score errors. Include the images
without usable labels. For every nonempty reading add +96 to the
next class after the winner, wrapping around. Check the new winner and
recovered RGBA, and that subtracting the change recovers the complete
original. A decision explicitly edited by a user must never appear as
automatic. Check blank pixels, noise requiring multiple blocks, visually
distinct specimens with the same reading, a fabricated unassigned shape,
changed image content with unchanged scores, corrupt transfers and
adversarial lengths. Exercise original rubbing, clay and seal material in
a separate cross-script check. Verify one input downstream, including a
case with no accepted text.

Accept for an optional interface only with exact image recovery, exact
edits and no unedited selection changes on the handwriting set. Retain
all discrepancies. If any criterion fails, keep the established separate
image return and document the failing layer. Report bytes and single-core
time without claiming smaller activations, general recognition, or a
solution to character semantics. Bound each local run to one CPU, 5 GiB,
zero swap and two hours. Use the same private, noncommercial source policy
as the [original transfer](../../transfer/preparation.md).
