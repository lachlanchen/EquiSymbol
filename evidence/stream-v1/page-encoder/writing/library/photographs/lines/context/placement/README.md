# The pointer often finds the right mark inside the wrong interval

The [continuation results](../) count a single-glyph answer only when the selected interval contains exactly that glyph. We matched each typed question to the reader's observed sequence by edit distance. A location is unique if every minimum-cost path puts the intended character at the same observed position and no such path deletes it. We required that the character occur only once in the original. This leaves repeated marks, deletions and ambiguous alignments in the totals and outside the diagnostic subset.

**On the second Chinese mono setting, Context selected an overlong interval in 135 of 136 uniquely placed and correctly drawn misses.** In 131 cases that interval covered the correct position. It selected one other glyph already present in the question once and no single absent mark. The [predeclared majority test](plan.md) therefore fails. The first intervention should train the extent of a reference and check real multi-glyph references alongside single glyphs.

| Panel and line reader | Correctly drawn but missed | One absent mark | One present mark | Longer interval | Of which cover the target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Second Chinese mono, Predict | 138 | 2 | 0 | 136 | 133 |
| Second Chinese mono, Print | 141 | 0 | 1 | 140 | 136 |
| Second Chinese mono, Context | 136 | 0 | 1 | 135 | 131 |
| Second Chinese mono, Rotate | 139 | 1 | 1 | 137 | 132 |
| Second Chinese mono, Flat | 10 | 1 | 1 | 8 | 2 |
| Second English mono, Predict | 136 | 131 | 0 | 5 | 1 |
| Second English mono, Context | 38 | 38 | 0 | 0 | 0 |
| Earlier English Ming, Predict | 133 | 119 | 0 | 14 | 11 |
| Earlier English Ming, Context | 0 | 0 | 0 | 0 | 0 |

Each row starts with all 256 test subjects. Of 256 second Chinese mono questions, 254 had a unique position for Context. One repeated the subject and one had no unique placement. The model selected 116 correctly drawn subjects, chose one incorrect rendering at its true location and missed one incorrect rendering. The remaining 136 are the misses analysed above. The streams contained 430 spaces against none typed, but Flat inserted 1,461 spaces and missed fewer visible subjects. Space counts alone are insufficient to identify a cause.

For the second English mono questions, the 38 Context diversions were to a single repeated shape absent from each corresponding typed request. No diversion in that set used an unnamed raw crop. A shape can be absent from one question and be the correct subject of another. Suppressing a specific glyph or clipping all requests to one cell would compromise open-vocabulary reading.

[Aggregate results](result.json) retain the counts of other shapes, spaces, ambiguous sites, repeated marks, missing responses, type concentration, and locations relative to the original. The 36,864 observations cover all six line readers on 6,144 questions. The direct comparison to the old grade ledger checked each stream, each selection and visibility, without generating or changing answers. A single CPU core took 57.1 s, peaking at 1.34 GiB with no swap. This exploratory analysis reuses all subjects and cannot confirm an improvement on fresh questions.
