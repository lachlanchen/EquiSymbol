# A photograph of a rubbing can enter the visual alphabet

The [camera](../../../../../radial/stream_rubbing_reader.py) takes an unmarked photograph. A small classifier admits likely rubbings. The localizer compares proposals across views and requires at least three proposals, with two scores of at least 0.22. Each selected rectangle becomes a symbol with the exact pixels of the image plane. An optional learned stroke predictor returns a second sequence with the same number of positions. These streams are kept separate. Neither assigns a reading to an inscription.

## Replaying two complete collections

The [registered comparison](plan.md) admitted 934 of 985 Heji photographs and 162 of 164 Huadong photographs. All images count, including those declined. In the second collection **no entire page was localized exactly**. Users should retain the full image when quoting signs.

| Material | Reference positions | Proposed | Matched | Precision | Recall | F1 | Exact localizations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Heji | 9,252 | 8,290 | 7,094 | .856 | .767 | .809 | 160 |
| Huadong | 7,645 | 7,604 | 5,129 | .675 | .671 | .673 | 0 |

On the two collections, the learned brush gave soft F1 of .490 and .358. Thresholding the same ink gave .377 and .301. The paired differences were .113 (.109 to .117) and .057 (.053 to .061). Exchanging the input gave .275 and .228. For that control alone the donor pool includes proposals obtained on request from declined photographs. The main comparison counts no output on a decline. Intervals resample whole pieces. These are the same sources used in earlier comparisons.

## How often does the route interfere?

The test made 3,803 submissions with 3,441 distinct input keys. Of these keys, 362 occur twice. Among the 2,654 submissions outside the rubbing collections, two reached localization and **one ordinary book page was taken for a rubbing**, returning 47 spurious signs (transfer index 1121, zero based). There were no takeovers of the 48 historical charts, 96 vertical pages or 30 clay tablets. These are submission counts, with overlapping material across control sets. The result met the admission rule for optional automatic use. A false takeover is a reason to inspect the source and keep the option to disable the reader.

All 15,941 proposed cells including the false takeover were checked against the underlying rectangles. The original and predicted streams were reopened from framed images and carried through the native and partner alphabets without calling the partner language model. The picture transport test concerns emitted pixels. It does not attest to the correctness of a crop or the historical authenticity of a reconstructed line.

## Computation and reproducibility

On one CPU, the median full camera calls for accepted Heji and Huadong photographs were .84 s and 6.31 s. Separate brush calls took .079 s and .365 s. The additional release files occupy 8,358,929 bytes. The complete [production replay](freeze.json) took 4,280 s including checks. A [separate recount](result.json) reopens the archived frames and measures localization and drawing against the original annotations. These figures should not be used as a comparison with ordinary text generation.

The first setup missed a required book camera. A second check required bit equality of a floating-point admission score. The final run checks the decision itself and records numerical drift, up to .000364 across the transfer collection. Compared with the preserved accelerator run, 45 Heji and 40 Huadong pages differed in proposed boxes. On 7,526 and 4,580 aligned proposals all output masks agreed. The release preserves unaligned and missing proposals in the totals.

[Emitter](../../../../../research/emit_stream_rubbing_reader.py) · [Scorer](../../../../../research/grade_stream_rubbing_reader.py) · [Original image conditions](../drawing/plan.md)
