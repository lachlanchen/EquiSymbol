# Which part changed the reading?

The [two-stage refit](../README.md) recognized more STUST drawings
and failed the earlier handwriting margin. With a third residual
[shared across coordinate blocks](../shared/option.json), the
automatic release decision again failed on the handwriting group.
An additive address determines a vector, but training affects the
visual encoder and its normalization too. A smaller dictionary alone
need not explain either change.

Use **only** the old calibration images and counts. Freeze this
diagnostic before the shared model sees the external cases.
Inspect the initial Faces, dense continuation, two-stage and shared
three-stage continuations, and both initial conversions. Verify that
each conversion keeps all image features and that a change in the
classifier alone suffices to reproduce its old result. Cross all four
distinct image encoders with each of the six normalized dictionaries.
Also replace just the last normalization's mean and variance by their
Faces values in each continuation. Do not fit new weights. Keep
the entire 24,956-way choice set in each comparison. Compute with
FP32 image encoders and FP64 dot products, full-batch softmax,
in original source order. Replay the six archived top-one outcomes
on every image. Save top-five counts and calibration rows locally.
Publish aggregates, code and digests only.

Measure each arm's change in accuracy from Faces. Split the total
difference at either change order, and report both orders and their
average (two-variable Shapley allocation). Also compare the direct
conversion with its own refit, with the same two orders. The residual
difference between the two orders is an interaction. A crossing can
be badly mismatched and does not estimate how a fresh model trained
on those codes would behave. Exclude any cross-arm pairing as a
deployment choice. Preserve previous disclosures, decisions and
source terms. Use a single CPU, no GPU, up to 5 GiB host memory
and zero swap within one hour.
