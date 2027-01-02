# Can another occurrence of a shape correct a reading?

On 62 further Chinese passages, repeated shapes reduced the total number of transcription edits by 243. The same intervention changed the count of correctly located answers from 40 to 41 out of 248. The estimate for the difference in accuracy includes zero.

[Plan](protocol.md) · [Passages](population.json) · [Readings](read.json) · [Answers](freeze.json) · [Scores](result.json) · [Recount](check.json)

## Repeated marks as evidence

The [earlier experiment](../ink-pressure/) determined the camera. We used Pressure for all three conditions. Local keeps the original per-position readings. Shared assigns a common name to identical 16 by 16 binary shapes among eligible two-coordinate marks. Shifted takes the grouping key from a neighbouring position. A gap or unclassified mark retains its original reading. The page can provide evidence for each question but we do not let a question rewrite the page. Both questions keep the same previous-question protocol.

Let a mark pay its excess local cost for its own reading, plus ten nats if it disagrees with the common name. With name h fixed, the cheapest cost is the smaller of the excess g(h) and ten. Choosing the best name minimizes the sum, equivalently maximizing the total discount max(0, 10 − g(h)). We can therefore add votes only where the discount is positive. A lead greater than ten persists when we add any one site. A tie keeps the original readings. [Lean source](../../../research/formal/RepeatedShapes.lean) and [kernel check](kernel.json) cover the optimization. An optimal name under these costs can still be a wrong transcription.

## Answers and print

The images contain [Chinese development passages](https://github.com/MatNLP/CMedMRC/tree/6f7b2f30516f566f60d102e190485fa267b69041) from [CMedMRC](https://aclanthology.org/2021.findings-acl.197/). We measured short quotations only. These medical texts remain private. No clinical use or inference is supported. The print styles are [Smiley Sans](https://github.com/atelier-anchor/smiley-sans/releases/tag/v2.0.1) and [ZCOOL KuaiLe](https://github.com/google/fonts/tree/97b86ff6f36da243cc5de16185f9e82eebec2970/ofl/zcoolkuaile).

The same screen left 62 passages beyond the 128 used for model comparison. These passages and questions are separate, but the collection, rendering and typefaces are shared.

Each page carries two questions. Both counts page views with two exact answers. The pooled rows include both prints of each page. Swap counts exact answers against the original key after moving the image to the next passage. F1 includes failures. Edits and marks count the passage and its two questions once per print. Mean error gives each passage equal weight. Located requires exact wording and intersection over union of at least 0.8 over the nonspace character centres of the same accepted alternative. Earlier applies the [older denominator](../ink-pressure/positions.md).

| Method | Face | Asked | Delivered | Edits | Marks | Mean error (%) | Exact | Located | Earlier | Both | F1 | Swap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | KuaiLe | 124 | 124 | 3497 | 39572 | 8.92 | 9 | 9 | 9 | 0 | 0.238 | 0 |
| Local | Smiley | 124 | 124 | 789 | 39572 | 2.00 | 31 | 31 | 31 | 5 | 0.472 | 0 |
| Local | Pooled | 248 | 248 | 4286 | 79144 | 5.46 | 40 | 40 | 40 | 5 | 0.355 | 0 |
| Shared | KuaiLe | 124 | 124 | 3260 | 39572 | 8.31 | 10 | 10 | 10 | 0 | 0.234 | 0 |
| Shared | Smiley | 124 | 124 | 783 | 39572 | 1.99 | 31 | 31 | 31 | 5 | 0.472 | 0 |
| Shared | Pooled | 248 | 248 | 4043 | 79144 | 5.15 | 41 | 41 | 41 | 5 | 0.353 | 0 |
| Shifted | KuaiLe | 124 | 124 | 3431 | 39572 | 8.76 | 7 | 7 | 7 | 0 | 0.237 | 0 |
| Shifted | Smiley | 124 | 124 | 785 | 39572 | 2.00 | 31 | 31 | 31 | 5 | 0.472 | 0 |
| Shifted | Pooled | 248 | 248 | 4216 | 79144 | 5.38 | 38 | 38 | 38 | 5 | 0.355 | 0 |

Sharing changed 824 page positions and 51 question positions. It removed 282 edits and added 39. On KuaiLe, mean error per passage and its questions fell from 8.92% to 8.31%, with one extra answer. Smiley changed by six edits with the same number of answers. The displaced grouping also reduced errors relative to Local. Sharing with the right shape reduced them further, by an estimated 0.23 per hundred marks relative to the displaced grouping.

## Changes at repeated shapes

| Grouping | Print | Page edits | Page marks | Question edits | Question marks | Page changes | Question changes |
|---|---|---:|---:|---:|---:|---:|---:|
| Local | KuaiLe | 3301 | 37950 | 196 | 1622 | 0 | 0 |
| Local | Smiley | 765 | 37950 | 24 | 1622 | 0 | 0 |
| Shared | KuaiLe | 3091 | 37950 | 169 | 1622 | 794 | 51 |
| Shared | Smiley | 759 | 37950 | 24 | 1622 | 30 | 0 |
| Shifted | KuaiLe | 3257 | 37950 | 174 | 1622 | 425 | 35 |
| Shifted | Smiley | 762 | 37950 | 23 | 1622 | 13 | 1 |

Changes count individual readings altered from the original optical decision. The edit distance can stay constant after a change.

Gains and losses count individual changes from wrong to right or right to wrong. The last three columns give the change and the lower and upper percentile limits in percentage points, averaging both questions and both views before 10,000 paired draws over passages. Positive favours the first method in each contrast. The displacement check concerns exact answers. The seed was 30270428.

| Contrast | Gains | Losses | Exact | Located | Fewer edits |
|---|---:|---:|---:|---:|---:|
| Local − Exchanged | 40 | 0 | 16.13 / 10.89 / 21.77 | — | — |
| Shared − Local | 2 | 1 | 0.40 / -0.81 / 2.02 | 0.40 / -0.81 / 2.02 | 0.31 / 0.22 / 0.40 |
| Shared − Exchanged | 41 | 0 | 16.53 / 11.29 / 22.18 | — | — |
| Shared − Shifted | 3 | 0 | 1.21 / 0.00 / 2.82 | 1.21 / 0.00 / 2.82 | 0.23 / 0.14 / 0.32 |
| Shifted − Local | 0 | 2 | -0.81 / -2.02 / 0.00 | -0.81 / -2.02 / 0.00 | 0.08 / 0.03 / 0.13 |
| Shifted − Exchanged | 38 | 0 | 15.32 / 10.48 / 20.56 | — | — |

The model gained two answers and lost one against Local. Its paired 95% interval was −0.81 to +2.02 percentage points. Against Shifted it gained three with a lower limit of zero. The number of page views answered correctly twice stayed at five. Substituting another page left no correct answers. The visual comparison passed and the answer comparison failed. We retain Local in the application. These results concern short quotations on two renderings of the same source collection.

## Work and verification

The local table requires no training. The three conditions and displaced controls used a single CPU core and no swap. Reading and recording took 846.9 seconds and peaked at 4.03 GiB. An independent calculation checked 744 sessions and 180 estimates. The largest numerical difference was 2.22e-16.
