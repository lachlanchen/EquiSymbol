# Reading an entire low-resolution form

The earlier book check covers selected positions in a page. Here every word from the form annotations contributes to the denominator. All three systems received the unedited full PNGs of the 149 **training** forms from [FUNSD](https://guillaumejaume.github.io/FUNSD/). The original test split remains separate. The [scorer](../../../research/stream_forms.py) loads the annotations only after saving every response. Page identities, counts and timings are public. The response text and images stay local.

| Observation | Mean word F1 | Spatial recall | Mean F1 with another page | Median seconds |
|---|---:|---:|---:|---:|
| [Original](training-camera.json) | 28.0% | 26.2% | 7.0% | 1.34 |
| [Native patches at the size of the print](training-local.json) | 35.9% | 34.0% | 8.8% | 1.58 |
| [Remove printed rules first](training-ruled.json) | 46.2% | 45.3% | 10.0% | 1.61 |

The [input layer](../../../radial/glyph_form.py) estimates character size from connected components. It suppresses long thin lines before observing patches around the remaining ink. The learned compass and line weights stay fixed. The original reader reported vertical writing on 68 forms and a quarter turn on 18. Local patches yielded zero of each. After rule removal the counts were one and zero.

For each page, the [word comparison](../forms-plan.md) counts each occurrence once and ignores case, punctuation and order. Spatial recall further requires intersection with the annotated word. A separate order check found 24,087 of 24,154 unambiguously localized word pairs in the right order within a field. This is conditional on successful recognition and matching. It gives no measure of how entire tables or fields are read.

The [decision](decision.json) selects suppression followed by local observation. Mean F1 rose by 18.27 points against the original path, with a paired page interval of 15.48 to 21.18 points. The first improved form, 0000971160, went from one to 45 matches among 140 printed words. On the first loss, 0001463448, the count fell from 15 to 14 among 95. All 149 diagnostic forms met the size conditions. One of 728 control lines also qualified, remaining incorrect on every path. The 156 original book pages and 180 layout images followed their previous routes.

A majority of word occurrences still failed. The first page shows ordinary Latin letters confused with less frequent symbols, split lines and extra marks. More work on recognition and the positioning of small print is warranted. These development comparisons and the [predeclared criteria](../forms-recovery-plan.md) support selection within this experiment only.
