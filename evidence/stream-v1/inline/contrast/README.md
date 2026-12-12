# When a drawing looks like print

A harder training set reduced false detections on six additional illustrated books. The verifier found 38 of 62 drawings and added 17 extra boxes. The [previous verifier](../print/README.md) found 54 and added 107. The new classifier reduced alarms on text-only paragraphs from 12/22 to 1/22. It also discarded 16 more genuine pictures. The automatic deployment criterion [failed](result.json).

| Rendering | Matches / truth | Extra boxes | F1 | Previous F1 | Complete positive paragraphs | Negatives with a box |
|---|---:|---:|---:|---:|---:|---:|
| New English, serif | 38/62 | 17 | .650 | .484 | 6/22 | 1/22 |
| Same, sans | 36/62 | 17 | .626 | .516 | 5/22 | 2/22 |
| Same, binary | 16/62 | 13 | .352 | .301 | 3/22 | 5/22 |
| Earlier six English books | 28/52 | 17 | .577 | .356 | 7/20 | 1/20 |
| Earlier Chinese, standard | 41/56 | 0 | .845 | .914 | 31/45 | 0/45 |
| Same, alternate | 41/56 | 2 | .828 | .107 | 32/45 | 2/45 |
| Same, binary | 11/56 | 1 | .324 | .398 | 6/45 | 1/45 |
| Earlier Chinese, publisher layout | 75/93 | 476 | .233 | .117 | 22/71 | 4/71 |

The new serif result has a paired 95% interval of −.060 to +.242 F1 against the previous verifier. Resampling used all six works as clusters. The interval against the first detector is +.104 to +.466 and that against transferring boxes from another book is +.500 to +.742. The target was .80 F1 with positive lower bounds against all three. Only the first row is a new primary test. The [book selection](material.md) took all eligible illustrations from the six works. Typesetting is controlled and image inclusion follows the source markup. The last row reuses earlier material including development pages. The [original test](../README.md) describes earlier text exposure.

The first paragraph from [Stories of Useful Inventions](https://www.gutenberg.org/ebooks/41219) shows four signs in one line. All four matched, but six extra boxes overlap actual drawings. The entire book contributes 14 of 17 false positives. All five marks for colours in [Egyptian Decorative Art](https://www.gutenberg.org/ebooks/70049) went undetected. Thirty-three of the 38 matched primary placements also met the separate ink-coverage and purity requirements. Every returned rectangle survived the visual carrier exactly. That check includes mistakes in where to cut.

## Training and verification

The [training procedure](../../../../research/train_stream_contrast.py) kept the 94,773-parameter centre network fixed. It updated the 59,133-parameter verifier for 6,144 steps on a bank of 131,072 distractors and 25,248 positive crops from 32,768 generated fragments. No evaluation illustrations matched the recorded training hashes. The [fit](fit.json) took 1,026 seconds, with a 1.84 GB peak on one CPU core. The two detectors have identical serving dimensions. The [development selection](threshold.json) fixed the cutoff at .786841 across works and faces. The [prediction archive](freeze.json) closed before the [scorer](../../../../research/grade_stream_contrast.py) joined all 644 pages. Calibration and inference took 296 seconds together. The median combined detector time on a new page was 357 ms. The [plan](plan.md), [sources](sources.json) and [emitter](../../../../research/emit_stream_contrast.py) keep all controls. Source text, rasters and individual placements stay local.

The new filter remains experimental. A useful next test should distinguish alternate proposals for **one** drawing from adjacent drawings on the same line, and measure losses on narrow marks separately.
