# The same reader on light and dark print

A page reader answering questions from English screenshots gave **525 exact answers in 768 trials**, compared with 404 for its previous camera. The gains were largest on the narrow dark screen. With another paragraph in place of the real one, it gave one exact answer in 768. It used the small visual reader and no external language model.

[Protocol](protocol.md) · [Sample](source.json) · [Rendering](render.json) · [Inference](read.json) · [Pixel checks](seal.json) · [Paired estimates](result.json) · [Verification](check.json) · [Reachable answers](reach.json)

## What changed at the camera

Root reads the page and both questions in succession. A response can point to marks in the input or use one of eight learned replies. We replaced the earlier recognition of separate regions with a 1,983,104-parameter camera that reads complete lines. Stream keeps those observations for the next question. Each proposed mark has an address in the original image. A quoted answer carries both the original ink and the camera's interpretation. The reader, output rules and questions stayed fixed.

We selected 96 paragraphs from 48 new Wikipedia articles and 96 comments from [SQuADShifts](https://modestyachts.github.io/squadshifts-website/) ([Miller et al.](https://proceedings.mlr.press/v119/miller20a.html)). The screen excluded whole passage matches and shared runs of 47 normalized characters with the relevant reading training sets. We took the first two questions for each paragraph. A browser printed all 384 questions and the complete paragraphs in a light, wide DejaVu Serif layout and a dark, narrow Lato layout. These are controlled screenshots. Both layouts and questions from the same article or comment stay together for uncertainty estimates. This comparison cannot predict performance on arbitrary photographs or handwriting.

| Page and question | F1 | Exact | Exact and located | Both answers exact |
|---|---:|---:|---:|---:|
| Earlier camera | 65.18 | 404 | 385 | 118 |
| Stream | 76.82 | 525 | 510 | 180 |
| Stream with typed question | 76.49 | 522 | 505 | 178 |
| Stream with displaced page | 0.26 | 1 | — | 0 |
| Both typed, once per paragraph | 78.96 | 271/384 | — | 99/192 |

The first four rows use 768 questions in 384 two-turn sessions. We include unavailable answers with zero credit. The location test requires an exact quotation with at least 80% coverage of the annotated nonspace character centres and at least 80% precision against the same span. Learned answers cannot pass. The two questions have to be exactly right together in the last column. F1 uses normalized word overlap on a 100-point scale.

With the earlier camera, 242 answers were exact in the wide format and 162 in the narrow one. Stream gave 266 and 259. It agreed with itself on 353 of 384 questions across formats, against 174 for the earlier camera. Layout, resolution, font and colour all changed together. A difference between the layouts has no single identified cause.

With 10,000 stratified cluster resamples, Stream gained 11.65 F1 points (95% interval 9.20 to 14.18), 15.76 points of exact accuracy (12.76 to 18.88) and 16.28 points of exact quotation with location (13.28 to 19.40). It trailed typed input by 2.14 F1 points (0.47 to 3.91). The gain in physical quotations came at some cost. Median seconds for two pictured questions, including reading the page, went from 0.070 to 0.084 on the wide layout and from 0.078 to 0.090 on the narrow one. The full comparison of 1,728 sessions took 158.48 seconds on one 4090 D. These timings exclude the operating system's browser rendering job.

## The largest remaining loss comes after seeing the words

We [tested every legal interval](attainable.md) at the original coordinates. A quotation with the necessary wording and location was available on 747 of 768 Stream trials, up from 669 with the earlier camera. Stream missed 237 of those 747, despite having the words in view. Of the 21 others, 19 lacked the wording and two were unavailable. A second, exhaustive enumeration covered 84,666,288 Stream intervals. It agreed with the exact search. The [Lean derivation](../../../research/formal/StreamProjection.lean) accounts for intervals where precision drops and recovers as an answer grows. See the [kernel record](kernel.json). This is an upper bound on one form of copying, with no claim that the camera understood the remaining questions.

## Where the scores apply

The GPU reading passed all the registered comparisons. The first [CPU check](delivery.json) did not reproduce the same records. Its comparison treated tuples in memory as different from arrays stored in JSON. A change of selected location on the second question of one phone page also occurred in both the pictured and typed question conditions. The [CPU evaluation](../desktop-reading/protocol.md) treats that device as a separate experiment.
