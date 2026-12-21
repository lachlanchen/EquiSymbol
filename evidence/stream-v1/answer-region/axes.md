# Which way up is the photograph?

The [measurement](method.md) uses the pixel grid of the supplied masks. The first source check stopped because the size stored in a JPEG can differ from the displayed size of the photograph. No fit or model call had begun.

In the training archive 6,000 coded images match the dimensions of the question record and its mask. The other 494 have EXIF orientation 6. Every one of those masks has the dimensions in the question record, with width and height exchanged relative to the coded image. The validation source headers show 1,052 direct matches and 79 with the same orientation and exchanged axes. No validation mask or answer was used to resolve this.

For exactly that mismatch, rotate the decoded pixels 90 degrees clockwise. Leave the published rectangles, questions and mask pixels in place. Rotation is a pixel permutation and requires no resampling. Reject unexplained dimensions. The [fixture](../../../tests/test_answer_region_source.py) checks a nonconstant asymmetric raster against both an independent array rotation and the ordinary reader. The [source receipt](source.json) records the two orientation counts again from full decodes.
