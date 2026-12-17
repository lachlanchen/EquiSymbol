# Reading a page when the answer is a drawing

[Design](protocol.md) · [Materials](sources.md) · [Original output records](freeze.json) · [Pixel audit and paired comparisons](result.json)

A reader can retain an unencoded drawing on a supplied glyph stream yet fail to find it on a printed page. **None of the four readers returned both drawings correctly in both arrangements on a single paragraph.** In the English sans-serif condition only one of 64 paragraphs even had all four required cuts available. The Chinese pages often had the right cuts and the reader still chose the wrong part of the page.

## What the reader received

We used 128 previously tested passages with two questions each. The new intervention replaced the two nonoverlapping answer phrases with two different historical drawings from illustrated book layouts. We interchanged those drawings and retained an intact copy for comparison. Each version was printed in two typefaces, giving 768 page images. All 256 drawings differ from the 28,534 register entries at the specified rendering, even after trimming the white margin. The model saw the raw PNG and the question. It had no drawing index, cut coordinates or list of possible answers. The trials measure use of the surrounding language when a sign occupies a phrase's position. They cannot establish recognition of the sign's historical meaning.

Bound uses six contextual stages. Posterior, Forecast and Shifted use four. They differ in their [training objective](../evidence-geometry/protocol.md). All use the same camera. A correct return requires **one original cut** at the requested position matching the whole drawing, with the original gray levels, no extra ink and only the exterior white margin ignored. We count the answer before any spelling.

## Limits of a fixed camera

Each row covers 256 requests with drawings, two questions and two arrangements on each of 64 paragraphs. Available counts requests with any single exact cut. Coded counts the subset assigned a symbol by the camera, which may be a misreading. All four counts paragraphs with every required cut available. The four model columns count individual exact returns on the same 256 requests.

| Language | Print | Available | Coded | All four /64 | Bound | Posterior | Forecast | Shifted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| English | sans | 37 | 30 | 1 | 6 | 2 | 2 | 2 |
| English | serif | 57 | 42 | 2 | 5 | 3 | 3 | 3 |
| Chinese | sans | 200 | 142 | 30 | 9 | 8 | 8 | 9 |
| Chinese | serif | 184 | 121 | 28 | 9 | 6 | 6 | 7 |

Across these correlated conditions only 478 of 1,024 target drawings had an available cut. Bound found 29, with a different working glyph on 16 of those hits. Removing question content yielded 66 individual hits. An indiscriminate reader can succeed on one question by accident. Erasure never succeeded on the complete four-way condition. All paired differences in the primary outcome and all their 95% intervals are zero. Neither the bilingual success criterion nor the predictive comparison passed.

## Intact text, approximate location and exact return

Intact counts correct locations on the 128 questions before editing. Location permits a region covering at least half the requested ink and less than half the other drawing, with no additional visible marks under the majority rule. Exact applies the stricter comparison above. Erased counts exact successes with question content hidden. Changed is the number of exact source hits whose proposed glyph differed from that source. Last counts paragraphs with all four approximate locations. There were no technical failures on the intact-question calls.

| Language | Print | Reader | Intact | Location | Exact | Erased | Changed | All four locations /64 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| English | sans | bound | 75 | 30 | 6 | 3 | 3 | 0 |
| English | sans | posterior | 64 | 13 | 2 | 0 | 1 | 0 |
| English | sans | forecast | 64 | 13 | 2 | 1 | 1 | 0 |
| English | sans | shifted | 62 | 13 | 2 | 0 | 1 | 0 |
| English | serif | bound | 86 | 28 | 5 | 2 | 4 | 1 |
| English | serif | posterior | 77 | 15 | 3 | 1 | 2 | 1 |
| English | serif | forecast | 76 | 16 | 3 | 1 | 2 | 1 |
| English | serif | shifted | 75 | 16 | 3 | 1 | 2 | 1 |
| Chinese | sans | bound | 40 | 10 | 9 | 34 | 6 | 0 |
| Chinese | sans | posterior | 31 | 8 | 8 | 8 | 5 | 0 |
| Chinese | sans | forecast | 31 | 8 | 8 | 8 | 5 | 0 |
| Chinese | sans | shifted | 31 | 9 | 9 | 8 | 6 | 0 |
| Chinese | serif | bound | 40 | 9 | 9 | 27 | 3 | 0 |
| Chinese | serif | posterior | 34 | 6 | 6 | 8 | 4 | 0 |
| Chinese | serif | forecast | 34 | 7 | 6 | 9 | 4 | 0 |
| Chinese | serif | shifted | 34 | 8 | 7 | 9 | 5 | 0 |

The [independent pixel check](../../../research/inline_reading/grade.py) authenticates every delivered original and working stream against the page, drawing and chosen coordinates. It retains the less demanding location criterion separately. The [training comparison](../mark-transport/protocol.md) asks whether current reading layers can better select the available signs. Reaching missing signs requires changing how a page becomes a stream.
