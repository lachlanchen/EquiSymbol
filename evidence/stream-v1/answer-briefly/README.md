# A short answer from a glyph stream

An explicit request for brevity raised whole-answer matches from **0 to 30 of 288** questions. Keeping that request and recovering the exact spelling of the question from its glyphs raised the count to **54 of 288**. The second step also reduced the time for 288 requests from 317 to 56 seconds. Only four of the 96 underlying questions received a matching answer in all three language versions.

[Design](protocol.md) · [Question selection](questions.json) · [Generation](responses.json) · [Image and glyph checks](seal.json) · [Paired comparisons](result.json) · [Recount](check.json)

## Matched requests

The [first experiment](../open-questions/) suggested that continuing beyond a short answer could exhaust a 192-decision budget. This comparison used the next 96 eligible [MKQA](https://aclanthology.org/2021.tacl-1.82/) groups, each in English, simplified Chinese and traditional Chinese as used in Taiwan. Every request began a new conversation with the same Qwen3-VL-8B-Instruct companion. A single additional instruction asked for the shortest complete answer in the language of the question. The writer had the entire original budget to stop and emit a visible response. We kept every decision through the natural stop or the limit. This is an input and instruction comparison with fixed weights.

| Input | Completed | English | Simplified | Traditional | Whole | Mention | All three | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rendered question | 105 | 0 | 0 | 0 | 0 | 45 | 0 | 1,543.3 |
| Rendered, short | 287 | 19 | 6 | 5 | 30 | 46 | 2 | 317.4 |
| Spelling from glyphs, short | 287 | 33 | 13 | 8 | 54 | 65 | 4 | 55.6 |
| Second typeface | 98 | 0 | 0 | 0 | 0 | 36 | 0 | 1,594.7 |
| Second typeface, short | 283 | 19 | 6 | 3 | 28 | 47 | 1 | 363.5 |
| Second typeface with proposed reading, short | 285 | 28 | 9 | 6 | 43 | 62 | 3 | 371.5 |

The language columns count whole matches out of 96. Whole and Mention count replies out of 288. All three counts groups out of 96. A whole match requires the normalized entire answer to agree with a listed alternative. A mention can contain other words. Neither measure verifies facts beyond those alternatives. Unfinished responses always receive zero credit. Exposure of the pretrained writer to this public material is unknown. This selection of answerable types differs from the full benchmark.

## What changed

* **Instruction.** Among rendered questions the gain in whole matches was 10.42 percentage points (95% interval 6.25 to 14.93). The mention rate changed by 0.35 points (−4.52 to 5.21). A large improvement in completion does not by itself show better knowledge.
* **Input representation.** All 288 glyph streams from typed questions supplied a reversible spelling. Compared with the same short instruction on a rendered question, this route gained 8.33 points in whole matches (4.17 to 12.85) and 6.60 in mentions (2.08 to 11.46). The rendered route took 5.71 times as long (4.55 to 6.88). Both routes returned answer glyphs. Recovery of the spelling changes which input the pretrained companion consumes. It does not demonstrate that the native visual network acquired those facts.
* **Unfamiliar print.** On the second typeface, 91 of 96 traditional Chinese short replies ended within budget. This missed the stipulated 95% in each group by one reply. Providing a reading beside the picture helped but depended on the failed condition. The separate short-answer option therefore applies only to typed or glyph input. The second typeface is controlled print, with no camera noise.

The 10,000 paired draws resampled whole question groups. Measurements used one RTX 4090 D and one CPU core. The request totals include returning the output marks with the model loaded. They exclude restoration, startup and archiving. The complete production run took 4,352 seconds. The largest numerical discrepancy in the independent recount of 1,728 observations was below 5 × 10⁻¹³. Only counts, timings and digests are public.
