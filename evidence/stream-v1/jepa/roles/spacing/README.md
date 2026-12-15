# What survives a change of camera?

Better segmentation recovered missed fields, but reordering the two fields by a [predicted visual direction](../) still lost more answers than it recovered. We offer the [local spacing camera](../../../ilm/book/biography/texture/) separately. The combined change failed the [registered criteria](protocol.md).

## Both questions answered in the right order

Each pair asks about one subject, once for each field first. Both replies must recover both fields. The table covers the 12 rephrasings for 292 development and 315 test subjects. The two learned ordering rules use the means of three fixed seeds.

| Layout | Ordering | Development | Test |
|---|---|---:|---:|
| Previous | Original | 45.32% | 47.33% |
| Previous | Predicted direction | 37.38% | 39.98% |
| Previous | Moved training answers | 34.23% | 36.38% |
| Local spacing | Original | 54.08% | 53.99% |
| Local spacing | Predicted direction | 44.69% | 45.99% |
| Local spacing | Moved training answers | 40.90% | 41.46% |

Local spacing alone recovered 1,895/3,504 and 2,041/3,780 pairs. With this layout the first directional predictor gained 299 and lost 623 in development, then gained 330 and lost 643 on test. Even on the two familiar pairs, ordering by the predicted direction reduced test accuracy from 99.05% to 94.87% across seeds.

Compared with the earlier layout, the effect of reordering became 1.45 percentage points more negative in development [−2.19, −0.82] and 0.66 more negative on test [−1.08, −0.30]. These are paired differences between gains, sampled over connected groups of pages. The combined effect relative to the earlier reader was −0.63 points [−4.36, +3.62] and −1.34 [−4.43, +2.09]. The [full results](result.json) include separate formulation resamples, both languages, all per-form counts and each seed. The subjects, wordings and books overlap the preceding studies.

## Accounting

The [producer](freeze.json) reused the previous 265 unchanged pages. It computed 2,664 additional visual requests on the remaining 54, retaining 1,365,409,488 score values. The question predictor was unchanged. The 216 recurring control predictions on the first and last changed pages of both splits matched their original records exactly. An [independent pass](verified.json) confirmed all new positions and 34,410 order decisions, including refusals. No glyphs were synthesized. Emission took 43.20 seconds inside the process on one RTX 4090 D. Verification took 27.51 seconds on one CPU. Grading took a further 10.86 seconds. No extra fitting was needed.
