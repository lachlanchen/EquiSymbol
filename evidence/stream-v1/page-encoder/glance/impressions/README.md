# How much does a provisional reading help?

A photo of a line can preserve the answer but change its appearance. Here a camera supplied one uncertain reading for each cut. We tested whether averaging between the source pixels and the proposed print would help a frozen visual reader. It recovered many English answers missed with the raw cuts. Choosing the proposed print outright did just as well. The earlier native reader adapted to these cuts remains stronger in both languages.

## What counts as an answer?

The [earlier camera panel](../../../visual-selection/camera/focus/) contains 96 English and 76 Chinese MLQA articles. Each has two questions and two renderings, clean and damaged. These are rendered passages. Each table cell counts coverage of a reference answer in the **original cut geometry** across all four cases per article. A hit captures at least 90% of the ink of each answer character and no more than 10% of any outside character. The strict version requires every answer pixel and no other ink. The cut positions, camera measurements and page order were fixed before inference. A selection that ran beyond the size limit received no credit.

| Input and selector | English /384 | Chinese /304 |
| --- | ---: | ---: |
| Original cuts | 3 | 0 |
| Single suggested print | 112 | 8 |
| Average ink, hard matches | 112 | 7 |
| Average ink, independent hits | 111 | 7 |
| Average ink, exact overlap correction | 111 | 7 |
| Same correction, question erased | 6 | 3 |
| Earlier native reader adapted to these cuts | 158 | 62 |
| Earlier partner reader adapted to these cuts | 215 | 70 |

On the stricter measure the corrected variant had 103 and 7 hits, compared with 104 and 8 for the hard choice. Relative to the hard choice the article-paired 95% intervals for coverage were −0.78 to 0.00 and −0.99 to 0.00 percentage points. Relative to the earlier native reader adapted to these cuts they were −19.53 to −4.95 and −24.02 to −12.17. Both languages miss the [registered criteria](design.md).

## Why the distinction matters

The [estimator](overlap.md) computes mean ink and the expected indicators for matching runs of 1, 2, 4, 8 and 16 marks, including overlapping occurrences of a pattern. Its assumed probabilities come from the camera. The neural selector acts on those means. It does not integrate predictions of the nonlinear network over all possible pages. The overlap correction did not change any selected address from the independent approximation on this panel. A better model of the inputs need not improve the selected answer.

The frozen [381,666-parameter selector](freeze.json) used 40.22 s on one CPU core including recording, with prior cuts supplied. The [independent check](verification.json) recounts all 4,128 case and method decisions, 60 intervals and four fresh image calls. A separate automaton matched 44,800 features within 3.34 × 10⁻¹⁶. The [results](result.json) include both rendering conditions and previous methods. The [command](../../../../../radial/quote_impression.py) can accept an anonymous question image. Access to the original camera and local checkpoint is required.
