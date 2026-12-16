# Reading a whole page with 16.6 million parameters

[Reading outcomes](reading.md) · [Training](training.md) · [Image and text agreement](sensitivity.md) · [External comparison](../printed-questions/) · [Schedule audit](schedule-audit.json)

The smaller reader did particularly well on Chinese reading comprehension when given glyph positions. When it had to find its own boundaries it answered 133 of 512 questions exactly. Qwen3-VL-2B answered 136. These totals hide differences between Chinese news, reviews and English passages. On each of the four collections the 95% interval extended below the allowed three-point loss. A reader with **128 times fewer weights** has yet to show comparable quality on this task.

## When the reader must locate its own marks

[Passages and camera](protocol.md) · [Sealed predictions](transfer/freeze.json) · [Assessment](transfer/result.json) · [GPU costs](transfer/cost.json)

The same 256 passages appear in the earlier question experiments. Two questions concern each passage. Each of the four collections contributes 128 questions. The first numeric column uses supplied glyph boundaries. The four middle columns use uncut rendered pages, as do the last three. A hit requires all and only the visible marks in a reference span. The stricter count includes whitespace. It applies to extracted source ink. The generator returns text, so it has no corresponding physical score. The final column counts pages with both questions correct. Missing and unusable outputs remain in the denominator.

| Reader | Separated /512 | English news | English reviews | Chinese news | Chinese reviews | Page /512 | With spaces /512 | Both /256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | 138 | 62 | 43 | 18 | 13 | 136 | 121 | 24 |
| direct-erased | 12 | 2 | 3 | 5 | 0 | 10 | 9 | 0 |
| shared | 152 | 57 | 45 | 17 | 14 | 133 | 122 | 23 |
| shared-erased | 11 | 2 | 5 | 2 | 1 | 10 | 9 | 0 |
| shifted | 144 | 59 | 44 | 19 | 13 | 135 | 121 | 25 |
| shifted-erased | 11 | 3 | 5 | 3 | 1 | 12 | 11 | 1 |
| text | 150 | 58 | 44 | 17 | 12 | 131 | 117 | 28 |
| text-erased | 12 | 4 | 6 | 2 | 0 | 12 | 11 | 0 |
| predict | 101 | 45 | 27 | 11 | 5 | 88 | 73 | 12 |
| pages | 151 | 72 | 51 | 12 | 5 | 140 | 126 | 31 |
| anchor | — | 17 | 10 | 0 | 2 | 29 | 22 | 2 |
| small-linked | — | 48 | 32 | 19 | 14 | 113 | 85 | 13 |
| small-raw | — | 48 | 35 | 18 | 15 | 116 | 87 | 16 |
| small-swapped | — | 44 | 30 | 17 | 14 | 105 | 80 | 12 |
| small-erased | — | 4 | 4 | 2 | 2 | 12 | 7 | 0 |
| qwen-image | — | 61 | 39 | 27 | 9 | 136 | — | 25 |
| qwen-unique | — | 54 | 37 | 19 | 6 | 116 | — | 21 |
| qwen-text | — | 24 | 23 | 14 | 6 | 67 | — | 5 |
| qwen-question | — | 2 | 0 | 2 | 0 | 4 | — | 0 |

The Shared reader recovered the same 112 answers in both settings. Forty correct responses disappeared and 21 new ones appeared on the uncut pages. Removing the question cut accuracy on these pages by 24.0 percentage points (95% interval 20.5 to 27.9). Shared beat neither the matched Direct control nor the full generator reliably. The difference against Qwen on the same pages was −0.59 points [−5.08, 3.91]. The difference against Pages was −1.37 [−4.88, 2.34]. Supplied boundaries alone would not establish that the model reads a whole document.

## Cost for the original 64 questions

A single RTX 4090 D answered the same 64 questions three times per system, one at a time. These are elapsed times with the models resident. They include finding the answer on the page. Qwen generates text. The visual model selects original ink, limiting the comparison to answers visible on the page.

| Reader | Learned weights | Total, s | Median, ms | 95th percentile, ms | Hits /64 | Seconds per hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared with camera | 16,624,555 | 9.74 | 47.4 | 79.3 | 15 | 0.216 |
| Qwen image | 2,127,532,032 | 60.40 | 151.9 | 1075.1 | 16 | 1.258 |

The weight count includes 247,220 camera weights. The full reader takes 66,498,220 bytes of learned arrays and 525,864 bytes of buffers. Pages with this same camera uses 40,813,398 weights, a factor of 2.46. Against Qwen the measured elapsed-time ratio was **6.20** and the time-per-correct ratio was **5.82**. These measurements do not support a hundredfold latency claim.

## Reproduction

[Sealed plan](protocol.md) · [Training records](methods.md) · [Library exposure](library.md) · [Precision check](precision.md) · [Original generator calls](../printed-questions/result.json)

We reused the answers of the earlier comparisons from their signed ledgers. Before grading, a [variable-name correction](https://github.com/lachlanchen/EquiSymbol/commit/b32f2946) kept the generator record available across iterations. A second calculation checked 14,848 question outcomes, the paired counts, the transitions between boundary conditions, and 192 time records against the stored answers. Raw responses and book images stay with the original collections.
