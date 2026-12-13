# Recovering the boundary of an explanation

[Question and thresholds](plan.md) · [Five folds](reservation.json) · [Training schedule](schedule.json)

The single-box detector and the conditional detector each learn from
six thousand batches of eight unmarked page images. The first 509,449
parameters have the same initial values. From each ordered feature vector
of length 128, an extra five affine outputs predict the short-class log
odds and four coordinates. At inference the short box wins at strictly
positive log odds. The shared word landmark and all peak decisions use
the original formulation. Both branches and their shared features learn
jointly.

The target for the class decision is the height after the training
transformation. The added loss is binary cross entropy, averaged over
true peaks. Only the appropriate branch pays the explanation coordinate
loss at a peak. Each detector pays the original focal loss plus six
times mean smooth L1 regression on the eight standardized coordinates.
The original normalizers apply except on the short explanation branch,
which uses units of .04, .008, .19 and .005 page dimensions. The first
two and last two components locate the top left and bottom right,
respectively. The class label for the subsequent subgroup report uses
the original page height.

Both detectors share the same 1,087,848-parameter heading matcher within
each fold. It receives eight thousand batches of 128 word pairs. The
fixed-pixel comparator scores exactly the same candidate crops by cosine
similarity of normalized intensities. Calibrate rejection separately for
each setting. The criterion for learned matching also requires a positive
lower bound over this pixel comparator with conditional localization,
as in the [original study](../learning.md). The lower peak threshold
serves only as a diagnostic.

The [emitter](../../../../research/emit_stream_extent.py) archives
actual heading pixels, complete explanation crops, mark streams, scores
and first choices for every question. [Calibration](../../../../research/grade_stream_extent.py)
uses all five calibration outputs before assessment starts. Score the
assessment only after all five held sets are sealed. The
[recount](../../../../research/audit_stream_extent.py) reconstructs
coverage and precision directly on the original pages, decodes each mark
stream and checks its complete partition, solves the threshold problem
by exhaustive enumeration and verifies the intervals from page weights.
All scans and returned passages stay local.

The earlier experiments used these volumes. The new cross-validation
separates page and question identities within each fitted model. The
estimated uncertainty conditions on these fits and their overlapping
training sets. It does not cover redesign, selection of books or a
change of typeface.
