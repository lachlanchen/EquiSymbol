# What changes when a reader learns a wider range of strokes?

On 128 Chinese passages printed in two unfamiliar faces, varying the training strokes raised exact answers with a correct source location from 82 to 104 of 512. Predicting features at hidden positions raised that count to 114 while increasing the transcription error relative to stroke variation alone. The two measures selected different cameras.

[Protocol](protocol.md) · [Selection](population.json) · [Source geometry](positions.md) · [Training pictures](pens.json) · [Answers](freeze.json) · [Scores](result.json) · [Independent recount](check.json)

## Two fits with the same drawings

Hands is the [previous camera](../writing-hands/). We varied width, slant, spacing and stroke pressure in otherwise matched Chinese line practice. One quarter of the extra Chinese lines used the existing drawings, another quarter altered their strokes and half used one of six additional text styles with varied strokes. We fell back to the original ink on 172,860 exposures where the new face lacked a glyph. The word order, mixed-language rehearsal and answer model stayed fixed.

The Pressure and Predict cameras each took 32,768 updates on 3,145,728 presentations. We matched the initial weights, sample addresses and sequence of drawings by hash. Both learned from transcription alignments with CTC. Predict also learned to recover the fixed starting camera's features on aligned canonical images at hidden positions, with weight 0.5. This supervised use of [masked latent prediction](https://arxiv.org/abs/2301.08243) permits overlapping receptive fields. Inference uses neither the 148,224 fitted parameters for feature prediction nor the frozen teacher. Each camera has 2,019,774 parameters. The [second look](../local-glance/) and answer network are additional.

Pressure against Hands tests the training distribution. Predict against Pressure tests the auxiliary loss. An improvement compared with Hands alone cannot separate the two interventions.

## Answers and print

The images contain [Chinese development passages](https://github.com/MatNLP/CMedMRC/tree/6f7b2f30516f566f60d102e190485fa267b69041) from [CMedMRC](https://aclanthology.org/2021.findings-acl.197/). We measured short quotations only. These medical texts remain private. No clinical use or inference is supported. The print styles are [Smiley Sans](https://github.com/atelier-anchor/smiley-sans/releases/tag/v2.0.1) and [ZCOOL KuaiLe](https://github.com/google/fonts/tree/97b86ff6f36da243cc5de16185f9e82eebec2970/ofl/zcoolkuaile).

Passages share a placeholder title. We screened their normalized text, including 47-character runs, and required two questions with disjoint answers. Earlier work had opened this release but admitted no CMedMRC passages in its [article selection](../../native-grounded-v1/reading/). We used the first 128 of 190 eligible development passages. We held back the remaining 62 for [another comparison](../repeated-shapes/protocol.md). Pretraining exposure remains unknown.

Each page carries two questions. The column headed Both counts page views with two exact answers. The pooled rows include both prints of each page. Swap counts exact answers against the original key after moving the image to the next passage. F1 includes failures. Edits and marks count each passage once per print. Mean error gives each passage equal weight. Located requires exact wording and intersection over union of at least 0.8 over the nonspace character centres of the same accepted alternative. Earlier applies the [older denominator](../ink-pressure/positions.md).

| Method | Face | Asked | Delivered | Edits | Marks | Mean error (%) | Exact | Located | Earlier | Both | F1 | Swap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hands | KuaiLe | 256 | 256 | 8912 | 77004 | 11.72 | 21 | 21 | 21 | 1 | 0.281 | 0 |
| Hands | Smiley | 256 | 256 | 3181 | 77004 | 4.24 | 61 | 61 | 61 | 3 | 0.515 | 0 |
| Hands | Pooled | 512 | 512 | 12093 | 154008 | 7.98 | 82 | 82 | 82 | 4 | 0.398 | 0 |
| Predict | KuaiLe | 256 | 256 | 6575 | 77004 | 8.64 | 28 | 28 | 28 | 3 | 0.300 | 0 |
| Predict | Smiley | 256 | 256 | 1763 | 77004 | 2.35 | 86 | 86 | 86 | 10 | 0.563 | 0 |
| Predict | Pooled | 512 | 512 | 8338 | 154008 | 5.49 | 114 | 114 | 114 | 13 | 0.432 | 0 |
| Pressure | KuaiLe | 256 | 256 | 6441 | 77004 | 8.46 | 22 | 22 | 22 | 1 | 0.286 | 0 |
| Pressure | Smiley | 256 | 256 | 1575 | 77004 | 2.09 | 82 | 82 | 82 | 10 | 0.557 | 0 |
| Pressure | Pooled | 512 | 512 | 8016 | 154008 | 5.27 | 104 | 104 | 104 | 11 | 0.421 | 0 |

Stroke variation gained 21 answers on Smiley and one on KuaiLe. Average passage error fell from 7.98% to 5.27%. With the same questions and the wrong page, none of the three cameras returned a correct answer. With typed input the answer model gave 109 exact replies in 256 attempts. These results leave substantial errors even with perfect input.

## Paired comparisons

Gains and losses count individual changes from wrong to right or right to wrong. The last three columns give the change and the lower and upper percentile limits in percentage points, averaging both questions and both views before 10,000 paired draws over passages. Positive favours the first method in each contrast. The displacement check concerns exact answers. The seed was 30270427.

| Contrast | Gains | Losses | Exact | Located | Fewer edits |
|---|---:|---:|---:|---:|---:|
| Hands − Exchanged | 82 | 0 | 16.02 / 12.70 / 19.53 | — | — |
| Predict − Hands | 40 | 8 | 6.25 / 3.71 / 8.98 | 6.25 / 3.71 / 8.98 | 2.49 / 2.29 / 2.68 |
| Predict − Exchanged | 114 | 0 | 22.27 / 18.36 / 26.37 | — | — |
| Predict − Pressure | 18 | 8 | 1.95 / 0.20 / 3.91 | 1.95 / 0.20 / 3.91 | -0.22 / -0.35 / -0.08 |
| Pressure − Hands | 36 | 14 | 4.30 / 1.76 / 7.03 | 4.30 / 1.76 / 7.03 | 2.71 / 2.47 / 2.95 |
| Pressure − Exchanged | 104 | 0 | 20.31 / 16.80 / 24.03 | — | — |

Pressure met all three paired criteria. Adding masked prediction gained 18 answers and lost eight against Pressure. The interval for this net advantage was 0.20 to 3.91 percentage points. The same change added an average 0.22 transcription errors per hundred characters. The interval on error reduction lay below zero. The extra training objective therefore failed the combined test.

## What the camera retains

Typed gives the question and passage without an image. The other views below repeat earlier material, including the face that motivated the change. Each row counts questions from a single view. Bank words may be correct without a printed location.

| Group | Print | Eye | Asked | Exact | Delivered | Located | Both | Edits | Marks |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| en | sans | Hands | 256 | 163 | 256 | — | 53 | 110 | 63397 |
| en | serif | Hands | 256 | 164 | 256 | — | 55 | 41 | 63397 |
| en | sans | Predict | 256 | 165 | 256 | — | 56 | 89 | 63397 |
| en | serif | Predict | 256 | 164 | 256 | — | 55 | 35 | 63397 |
| en | sans | Pressure | 256 | 166 | 256 | — | 57 | 90 | 63397 |
| en | serif | Pressure | 256 | 163 | 256 | — | 54 | 39 | 63397 |
| story | kai_original | Hands | 452 | 132 | 452 | 124 | 20 | 1634 | 38385 |
| story | long_original | Hands | 452 | 69 | 452 | 69 | 6 | 4416 | 38385 |
| story | kai_original | Predict | 452 | 117 | 452 | 115 | 15 | 1179 | 38385 |
| story | long_original | Predict | 452 | 58 | 452 | 58 | 5 | 3930 | 38385 |
| story | kai_original | Pressure | 452 | 136 | 452 | 132 | 21 | 791 | 38385 |
| story | long_original | Pressure | 452 | 56 | 452 | 56 | 5 | 3954 | 38385 |
| stream | kai | Hands | 256 | 74 | 256 | 72 | 14 | 767 | 21228 |
| stream | long | Hands | 256 | 39 | 256 | 39 | 5 | 2964 | 21228 |
| stream | kai | Predict | 256 | 80 | 256 | 80 | 14 | 483 | 21228 |
| stream | long | Predict | 256 | 44 | 256 | 43 | 5 | 2483 | 21228 |
| stream | kai | Pressure | 256 | 77 | 256 | 77 | 13 | 236 | 21228 |
| stream | long | Pressure | 256 | 36 | 256 | 36 | 3 | 2500 | 21228 |
| transfer | zcoolqingkehuangyou_original | Hands | 452 | 0 | 452 | 0 | 0 | 23447 | 38385 |
| transfer | zcoolxiaowei_original | Hands | 452 | 93 | 446 | 93 | 12 | 3886 | 38385 |
| transfer | zcoolqingkehuangyou_original | Predict | 452 | 0 | 452 | 0 | 0 | 22641 | 38385 |
| transfer | zcoolxiaowei_original | Predict | 452 | 46 | 452 | 46 | 4 | 2530 | 38385 |
| transfer | zcoolqingkehuangyou_original | Pressure | 452 | 1 | 452 | 1 | 0 | 22807 | 38385 |
| transfer | zcoolxiaowei_original | Pressure | 452 | 67 | 446 | 67 | 6 | 3174 | 38385 |
| typed | plain | Typed | 256 | 109 | 256 | — | 21 | 0 | 77004 |
| zh | sans | Hands | 256 | 87 | 256 | — | 13 | 16 | 21228 |
| zh | serif | Hands | 256 | 88 | 256 | — | 16 | 14 | 21228 |
| zh | sans | Predict | 256 | 83 | 256 | — | 13 | 21 | 21228 |
| zh | serif | Predict | 256 | 83 | 256 | — | 13 | 31 | 21228 |
| zh | sans | Pressure | 256 | 82 | 256 | — | 12 | 19 | 21228 |
| zh | serif | Pressure | 256 | 86 | 256 | — | 14 | 19 | 21228 |

Pressure qualified for optional use. The older transfer panel gives a reason to retain the original reader. Exact answers fell from 93 to 68 of 904 with Pressure and to 46 with Predict. On Xiaowei the latter camera made 1,356 fewer edits than Hands yet lost 47 answers. Averaging transcription quality across the page can hide a change at a critical word.

## Geometry and cost

A [fixed pen](../../../research/formal/InkPressure.lean) mixes the value at each location with the largest nearby value, including its own. With known neighbourhoods and mixing weights in [0,1), the pass is injective. At the largest intensity where two images differ, the lower input cannot have a greater local maximum. Its strictly lower retained value separates the outputs. The uniform error cannot grow. Reversing intensity gives the corresponding thinning operation. The [nine checked declarations](kernel.json) concern fixed operations before rounding. Neither unknown page style nor resampling admits this guarantee.

One CPU core served each phase. Training used a single RTX 4090 D. Host and device peaks are GiB. Energy uses the whole board for the indicated interval. An [interrupted attempt](recording.json) left no accepted outputs. Its separate 1,652 seconds do not enter this table. Each camera counts invalid segmentations as failures.

| Phase | Wall seconds | Host | Allocated GPU | Board kWh |
|---|---:|---:|---:|---:|
| [population](population.json) | 56.5 | 2.16 | — | — |
| [pens](pens.json) | 13.2 | 1.81 | — | — |
| [preflight](preflight.json) | 46.6 | 3.80 | 6.77 | 0.0008 |
| [pressure](pressure.json) | 659.8 | 4.39 | 6.77 | 0.0453 |
| [predict](predict.json) | 858.8 | 5.48 | 6.77 | 0.0625 |
| [control](control.json) | 1948.3 | 2.80 | — | — |
| [varied](varied.json) | 1738.3 | 4.14 | — | — |
| [joint](joint.json) | 1746.6 | 4.67 | — | — |
| [freeze](freeze.json) | 464.3 | 3.43 | — | — |
| [result](result.json) | 102.6 | 1.15 | — | — |
| [check](check.json) | 105.9 | 3.28 | — | — |

The independent calculation checked 13,360 answers and 504 estimates. Maximum absolute numerical difference was 2.78e-16.

Both fonts came from digital rendering. The 512 questions represent 128 passage groups and many repeated words. Transfer to a photographed page or another domain remains unmeasured here. The test measures short source quotations. The gains do not establish safe interpretation of a document.
