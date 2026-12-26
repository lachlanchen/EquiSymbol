# A second look at the question

A small model learned which part of a photographed page would change if the reader asked a different question. It located 23,707 of 23,711 changing rows. On the same 96 CMRC articles, supplying that region as an additional enlarged picture yielded eight completely correct articles, compared with seven for the page alone and nine using the final strip of the page. The [predeclared comparison](protocol.md) fails. The deployed reader keeps the single view.

## Where the extra detail mattered

For each article the reader saw each of two real questions in both fixed cells and proportional print. We put the question last or first. Each print column counts exact stopped answers out of 192. The four and eight columns require every answer on the article to be correct in that many readings, out of 96 articles. These articles had already served in the [layout study](../spacing-transfer/).

| View | Last, grid | Last, prop. | All four | First, grid | First, prop. | All four | All eight |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whole page | 57 | 66 | 9 | 57 | 63 | 10 | 7 |
| Also enlarge final band | 62 | 66 | 12 | 59 | 62 | 10 | 9 |
| Also enlarge predicted band | 62 | 66 | 12 | 62 | 68 | 11 | 8 |

With the question first, the final band covered zero of the 9,796 rows that differed between the two questions. The predicted band covered all of them. Even with this advantage the prediction gained one article and lost two against the final band on the eight-read criterion (−1.04 percentage points, paired 95% interval −4.17 to +2.08). Against a single view it gained three and lost two (+1.04, −3.13 to +5.21). The 258 successes in 768 individual readings, up from 243 with the whole page, include repeated material.

With the question last, both extra views gave the same correctness decisions. They obtained 128/384 against 123 for Plane alone and 149 for the original reader with adjusted spacing. The difference against the latter was −5.47 points (−10.94 to −0.26). On the [32 earlier questions](../printed-language/) the prediction yielded 11 correct in each layout with 3/16 pairs each and no successes after removing the passage or the question. It retained seven of eight previous proportional successes. The 24 earlier book readings remained fixed in the pilot calculation.

## Training and cost

The [convolutional predictor](../../../equisymbol/visual_dialogue/change_field.py) saw pairs of images differing in their questions during training. One image suffices at inference. [Five passes](fit.json) over 7,788 prints from 649 training articles used 162 seconds on one CPU, producing [6,861 coefficients](../../../models/glyph-stream/second-look/field.safetensors) in 28,212 bytes. The [coverage bound](theory.md) holds for correlated rows. Its target is a region, with no direct supervision on the answer.

[Both extra views](data.json) added 294,912 visual positions to 435,326 across the reserved panel. [Writing](write.json) all 2,496 answers used 950 seconds on a single RTX 4090 D and 265.0 kJ of whole-board energy, with a peak allocation of 16.84 GiB. The reader retains the shared 8,767,123,696-parameter Qwen3-VL-8B-Instruct model and 81,920 learned Plane coefficients. The [closure](sealed.json) preceded [scoring](result.json). An [independent check](recount.json) repeated the location and answer calculations and all six paired intervals with 10,000 article resamples. All 384 comparable earlier Plane responses were reproduced. Only aggregates, checksums and the learned crop weights are public.
