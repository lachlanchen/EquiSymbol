# Why the camera loses nearby marks

On 478 illustrated paragraphs and their 478 matched ordinary pages, the existing detector found **80 of 153** clean close marks, against 645 of 653 more isolated ones. Teaching it about adjacent drawings changed which marks it found. It gained ten, lost ten and still recovered 80. The original detector remains in use.

[Design, sources and terms](design.md) · [Paired training pages](training.json) · [Evaluation sources](material.json) · [Preflight](preflight.json) · [Predictions](freeze.json) · [Results](result.json) · [Independent replay](replay.json)

## The controlled change

The two fits started from the same camera. Each update paired six original fragments with six new examples. We moved intervening blocks of text out of the space between illustrations while keeping the marks, total ink and image size fixed. Each fit saw 24,576 multiple-insertion cases over 4,096 updates.

| Camera | Clean close | Clean apart | Correct pages in order | Detection F1 |
|---|---:|---:|---:|---:|
| Original | 80 | 645 | 429 | .947 |
| [Spaced training](fit-spaced.json) | 69 | 642 | 422 | .937 |
| [Adjacent training](fit-adjacent.json) | 80 | 633 | 418 | .939 |
| Denominator | 153 | 653 | 478 | |

Clean means that the returned region covers the intended mark and meets the ink purity rule. A complete page requires the whole sequence of marks in order. None of the three detectors raised a false alarm on any of the 478 matched ordinary pages. The paragraphs were printed from the [CBETA edition](https://github.com/cbeta-org/xml-p5/tree/7a838f655fbcc8232caccf9c155857e658452779/T). Results concern this printing and these book sources. [Usage terms](https://cbeta.org/copyright) apply to the source. Images and predictions remain private.

The 153 close sites represent 48 distinct images. On first occurrences the original detector found 27, spaced training 22 and adjacent training 24. Resampling the 88 source files, the 95% interval for adjacent minus original clean close recall was −13.87 to +7.69 percentage points. Against spaced training it was −3.10 to +14.47. The extra training also reduced detection F1 on an earlier English book layout from .845 to .804. On 288 earlier ordinary pages, false alarms rose from 9 to 31.

## Where the ink disappears

For **59 of 73 missed close marks**, the original detector already proposed a region with enough overlap before thresholding. Fourteen lacked even an internal voting site. Adjacent training reduced that second count to seven, but 66 overlapping candidates then fell below the cutoff. A plausible next use of the existing scores is to inspect proposals near a confident mark, while keeping the threshold for an isolated detection.

The three detectors took 55.15, 54.05 and 52.31 seconds respectively on one RTX 4090 D over all 1,932 pages, including instrumented proposal recording. Generation and verification took 171.93 seconds in total. The [separate recount](../../../../research/replay_stream_neighbors.py) verified 11,592 assignments, 3,854 marks and 2,425 nonempty streams. We corrected its handling of four absent distance counts in the zero-target group. They must all be zero. The original predictions and score file stayed fixed.
