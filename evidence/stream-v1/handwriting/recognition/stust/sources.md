# A separate handwriting test on original specimens

Modern handwriting is an everyday way to supply an unfamiliar glyph.
The earlier [character reader](../../character/sources.md) trained on
historical shapes, a cursive collection, manuscript pages and typefaces.
The [external calligraphy studies](../../transfer/) mix writing styles and
periods. They have already informed model development.

## Source reservation

Use the [STUST EECS Chinese MNIST collection](https://scidm.nchc.org.tw/dataset/stusteecs_chinese_mnist)
under its [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
terms for noncommercial research. Obtain the test file from the
[Parquet conversion](https://huggingface.co/datasets/AlienKevin/STUSTEECS_Chinese_MNIST/tree/e844da9b320285a407ea06cc0f42f03bba31c404).
Its 140,795,171 bytes must hash to
`fc5973519bee4cf290d95c9e4e50304a4c2405c0e079eb77aaf34abe2a04da93`.
This is a test of that distribution. We cannot verify whether its split
reproduces a publisher assignment by hand. Do not use its training release,
test material or class frequencies for optimization, threshold selection,
early stopping or pressure to prefer one checkpoint over another.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。

* Keep every row, in the deposited order. Authenticate each original
  record, preserve the unmodified file and inventory invalid and blank
  fields. Verify original dimensions, polarity and decoded bytes.
  Inspect the first valid image in each of 12 equal row blocks.
  Do not use any reader outputs in this step.
* Compute a training-blind eligibility screen using only image addresses
  and labels. Use the original historical training shape identity from
  the [earlier split](../../character/sources.md) for a repeat and conflict
  check. A supervised recognition case needs one valid labelled character
  and a nonblank decoded recording. For the primary set remove any
  matching training mask and take the first occurrence per unique mask
  after removing conflicts. Preserve out-of-vocabulary examples as
  errors, and report results on the complete inventory separately.
  Record every reason for attrition. Retain at least 10,000 primary
  test cases and 1,000 labels for a new comparison.
* Keep the original encoded image and the grade key separate. Include
  both file and rendered-pixel commitments in the source ledger. Preserve
  the character and original row identifiers privately. Release aggregate
  statistics and file hashes. Use a single CPU, 5 GiB with no swap, one
  request at a time and a 30-minute limit per step. No new reader may
  see this panel before training, controls and scoring are fixed.

Image-only transfer and an answer based on a reference entry are separate
claims. The latter also needs a correct consultation and a correctly
generated response. Keep a specimen available in the visual layer for
every accepted or declined reading.
