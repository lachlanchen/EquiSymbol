# How large should the next view be?

[Before transfer](../reading-field/protocol.md) · [Where a fixed view fails](survey.json) · [Same network and training](../reading-field/equation.md)

## Why change the field of view?

The second image now enlarges a fixed fraction of a photograph. On the [4,096 training pages](../reading-field/material.json) we used the grid actually computed from each scan, all 9,729 word rectangles and the original rule for rounding crop edges. A question can have several answer words. For 714 pages no allowed rectangle encloses every word, even with access to its exact position. On 711 the writing spans too many columns, on seven it spans too many rows and on four both limits bind. On 703 of the 714 pages the answer has several words. This is a limit on what can be enlarged together. The reader also has the overview.

[ViCrop](https://arxiv.org/abs/2502.17422) uses internal evidence to select a second view. [LookZoom](https://arxiv.org/abs/2610.32664) learns from the attention of answers to higher-resolution images. [GapSight](https://arxiv.org/abs/2608.21762) teaches a crop policy from measured changes in answer loss. [Look Again, Then Trust](https://arxiv.org/abs/2612.05322) studies the stability of the answer after a second look. The location predictor here is already fixed. The question is whether a rule derived from the spatial distribution can improve what that same reader says under the same two image budgets.

## One intervention

A site chosen with probability $p_i$ needs to be legible. On $N$ equal area sites, an overview supplies $B/N$ samples to each. A second image distributes $C$ further samples evenly among the $k$ sites of a rectangle $R$. The expected log sampling density therefore increases by

$$
U_p(R)=p(R)\log(1+CN/(Bk)).
$$

Equivalently, normalise the intensities by $B+C$. The utility difference between any two proposals equals the reduction in relative entropy from $p$ to that normalised allocation. For a fixed area this selects the most probable location. For a variable area it trades coverage against the physical detail lost by spreading a fixed budget over more sites. The log treats a doubling equally at every scale. The model assumes uniform area allocation and does not imply that a second sample is independent, finer than the original pixel spacing or informative about a word. The task may need several separated regions.

Use the signed Field weights of the original full 8B reader and the two observations from the overview exactly as before. Use nominal budgets $B=384$ and $C=512$. Search every axis-aligned rectangle on the overview grid. Require at least two sites in each direction when that dimension has two or more sites, to allow adjacent ink for local context. Permit the whole page. Break exact ties by larger area, then upper edge, left edge and larger width. Round both sides outward on the original photograph. Render the second image from that exact region. Preserve its full source pixels in one reusable glyph. The normalised visual probability field passed to the selector is the same as for the fixed window.

For reproducibility use $2^{32}$ units of probability apportioned by the largest remainder of the exact binary64 fractions after normalisation. Break equal remainders in reading order. Round each log down to a multiple of $2^{-20}$ using a checked interval. Rank by the integer product. Retain integer addresses, mass and log factors, the underlying distribution and both runs of the original fixed decision for audit.

## What could disprove the proposal?

Run **all 2,801** original validation questions in the [infographic panel](../reading-field/infographics.json) in order. This extension is specified after the training geometry survey, before fitting the location coefficients or observing any validation outcome. Both studies share this validation set. No hyperparameter selection or model retraining. Use the same frozen bfloat16 backbone, single-turn instructions, maximum 64 decisions, visual output and early termination rules. In each of three conditions start from the original scan, taking the following measurements.

* **Variable** starts with the 384-site overview and uses the selected second view. This matches the fixed Field training and maximum visual cost including the first look. Recompute the observations directly and check against the sealed fixed run. Never obtain a question, prediction or crop from an answer key.
* **Full 1280** uses one uniform image with a limit of 1,280 sites. This matches the maximum summed visual budget across both passes. Different shapes and repeated prompt work mean the clock can differ.
* **Full 2560** uses one image with twice that allowance. It is a check against a less constrained conventional reader. Report its measured time, quality and peak memory as well. A larger input can make small signs legible when no view needs selecting.

Use the same grid function for all images. Rotate the three measurement orders by question. Make every call, including repetitions. Verify each condition on the first three training images for hardware feasibility before transfer. If the largest control cannot be run in 24 GB or the prompt does not fit, report this and omit the entire large condition. No selective dropping of questions. One registered phase at a time, 20 GiB host on one GPU, 8 GiB for CPU stages, one core, no swap, at most six hours for a model phase and 90 minutes for each other stage. Save cold restore, busy times, per-condition synchronized times including visual writing, physical counts and whole-board energy when available. For the original fixed reader separate timing on reused requests from any standalone measurement.

## Interpretation and release

Require both earlier sets of authenticated outputs and the complete new verification before any join to validation answers. Use the earlier grade conventions, a new paired image bootstrap with 10,000 draws (PCG64 seed 1200411), the question-weighted mean ANLS and two-sided 95% percentile intervals. Compare Variable with fixed Field, Whole 896, Full 1280 and Full 2560. Report exact, stop and invalid counts too. Include exact gains and losses, changed regions and one all-question distribution over chosen areas. Characterise the effect of additional uniform resolution with Full 1280 and Full 2560 compared to Whole 896.

The new selector improves the given fixed reader if the paired lower bound against Field exceeds zero. To recommend it as an alternative to uniform reading, also require positive lower limits against Whole 896 and Full 1280. Full 2560 is a quality reference at twice the nominal budget. No efficiency claim unless a paired timing advantage on the full common set accompanies quality within a predeclared 0.01 ANLS tolerance (lower limit above −0.01). Always retain the original view as a control. If no variable reader qualifies, keep the experiment public and offer the verified uniform reader separately. This does not change the gates of the earlier fixed-view test.
