# Changing white gaps restores answers on reserved pages

[Original spacing study](../page-phase/) · [Registered comparison](protocol.md) · [Inputs](data.json) · [New writing](write.json) · [Joint closure](sealed.json) · [Outcomes](result.json) · [Independent recount](recount.json)

The change in square-cell answers replicated on the reserved sample. Original went from **0 to 75 of 192**. The article-paired 95% interval for the 39.1-point gain was 32.3 to 45.8 percentage points. On proportional type the change was 2.1 points [−2.1, 6.3].

The same 96 articles, 192 questions and 384 layouts were reserved for [the paired training test](../twin-print/) before fitting. After training, before any grading, we fixed an additional comparison on these articles. We changed only the width of white gaps on the page. Flow closes narrow white columns and increases separation between rows. All original RGB values were recovered exactly. All readers wrote once per input with the same decoding rule and instruction.

| Reader | Raw square | Flow square | Gains | Losses | Raw proportional | Flow proportional | Raw four | Flow four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 75 | 75 | 0 | 70 | 74 | 0 | 13 |
| Plane | 0 | 57 | 57 | 0 | 64 | 66 | 0 | 9 |
| Mean | 0 | 66 | 66 | 0 | 70 | 71 | 0 | 12 |
| Affinity | 0 | 58 | 58 | 0 | 56 | 60 | 0 | 10 |

Raw and Flow count exact answers out of 192 in each layout. Gains and losses count square-cell changes in each direction. Four requires both answers in both layouts, out of 96 articles. A stopped answer must be legible and match the whole annotated string after deleting whitespace, within both the 128-action and 128-character limits. Each paired interval resamples entire articles with 10,000 shared replacement draws.

The primary test is the square gain for Original. The following comparisons are exploratory. Relative to Original, the square effect was smaller on Plane by 9.4 points [−15.6, −3.6] in signed difference, on Mean by 4.7 [−9.9, 0.0], and on Affinity by 8.9 [−14.6, −3.1]. Original gained 13 complete articles, 13.5 points [7.3, 20.8]. That still left 83 of the 96 articles with at least one error. In proportional type the net gain of four answers for Original hides ten gains and six losses.

The experiment used 1,152 previously written replies from the paired training study and 1,920 additional replies. The joint closure preceded both grading passes. A separate calculation verified all 3,072 histories and 32 interval estimates. Additional generation took 703.3 s and 190.0 kJ on one RTX 4090 D, including restore and verification.

The same page can change the layout seen by the image processor, the global scale chosen by its resizer, the specific patches seen together and the effective order of neighbouring strokes. This experiment identifies a joint effect. It cannot isolate those mechanisms. Publisher questions came from the CMRC training release, reserved within this study, with prior exposure possible. All answer contents remain local. No model or presentation becomes a default on this test.
