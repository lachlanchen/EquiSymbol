# Does a photograph show one character?

A single crop from a book can contain a drawing that has no code point. Sending it through a line reader can destroy the margins even when the reader returns just one cell. On 64 individual illustrations the unchanged camera produced a single cell 47 times. Only eight cells matched their entire source image. This comparison uses the first 16 original drawings from each of four groups.

The [registered model](design.md) uses a 48 × 48 ink plane and an aspect measurement. When the probability exceeds 0.8 and the frame fits, the input to the language model is the full RGBA picture. Otherwise the page camera runs. This adds 68,889 parameters and 279,764 model bytes. Four passes took 17.98 seconds on one RTX 4090 D. The threshold admitted 103 of 14,700 calibration pairs. Calibration did not include dense text paragraphs.

| Group | Single pictures kept whole | Horizontal pairs treated as one | Vertical pairs treated as one | Square pairs treated as one |
|---|---:|---:|---:|---:|
| Illustrated conversations | 506/512 | 11/256 | — | 24/256 |
| Hanziyuan | 256/256 | 2/128 | 17/128 | 13/128 |
| OBIMD | 254/256 | 0/128 | 24/128 | 8/128 |
| EVOBC | 251/256 | 1/128 | 29/128 | 28/128 |

The full frame retained every checked byte, including colours under transparent pixels. In the conversation set, balanced accuracy for single drawings and square pairs was 94.73% versus 50% for an aspect rule. The paired difference was 44.73 percentage points (95% family bootstrap interval 42.77 to 46.48).

**The model failed the automatic input test.** It sent 426 of 490 paragraphs directly to one position. It also misclassified 70 of 384 vertical historical pairs, compared with 3 of 384 horizontal pairs. A pixel comparison alone would have missed both problems. The decision leaves page processing unchanged. The [next test](layout/design.md) keeps the model and changes how it sees neighbouring signs and pages in training.

[Training material](source.json) · [Fit](fit.json) · [Prediction record](freeze.json) · [First failures, intervals and decision](result.json) · [Page reader](../crop-only/)
