# When faster line packing changes the source

[Decision rule](line-execution.md) · [Training-page measurements](line-training-bound.json) · [Three-way comparison](../../../research/evidence_geometry/program.py)

In the six-block reader, packing a page into a single strip was fastest on both sets of 32 training pages. It changed six sets of crop coordinates on the compressed images. This matters for a reader whose next input can be its own output. The quoted pictures agreed on all 64 requests, but the complete source stream can carry different pictures into the next question.

| Image | Ordinary | Focused | Packed | Focused agreement | Packed agreement |
|---|---:|---:|---:|---:|---:|
| Clean | 185.1 ms | 142.2 ms | 132.4 ms | 32/32 | 19/32 |
| JPEG | 218.7 ms | 175.9 ms | 161.7 ms | 32/32 | 14/32 |

Times are median totals across five warm passes per format on one RTX 4090 D, one host core. Each pass includes reading the page and returning a selection. Agreement includes the selected pictures, crop boundaries, spelling, visual stream, answer and confidence checks. The largest differences in confidence under packing were 0.00293 and 0.00588. The outputs were stable on repetition. Repeating an operation faithfully and preserving its result under a change in tensor shape are different requirements.

The [focused implementation](../visual-phrases/focused-result.md) matched all 64 records, with zero observed score and confidence drift. It advances to the development replay. No independent article or reference answer entered this selection.
