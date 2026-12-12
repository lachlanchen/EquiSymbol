# A spelling can go beyond the caption table

Each drawing carries its own original caption strip. The reader estimates the ruling pair by vertical ink continuity, finds transverse rules, chooses a low-cost partition of the occupied scanlines and sends the resulting crops to the original optical transducer. The model sees no list of captions during character recognition. It can still misplace a boundary, omit punctuation or misread a character.

The implementation keeps the narrow strip and each letter as separately addressable RGBA images. The literal image remains available when no label has a reliable reading. All 807 letter images round-tripped through the visual stream without reading hints.

## Changes on the same pages

This was a diagnostic follow-up to three known errors on the [previous comparison](../README.md), using the same pages. The [selection rule](settings.json) used 16 development pages. A disagreement changes a whole label to a new spelling only when every letter clears a .98 conditional score. A strong partial contradiction or a length mismatch can withhold the label. The score is conditional on exactly one letter in a crop. It cannot by itself detect a bad crop.

| Page group · method | Exact | Wrong | No answer | Character edits | Previously unseen complete labels |
|---|---:|---:|---:|---:|---:|
| 24 · whole | 155 | 2 | 8 | 29/360 | 0/4 |
| 24 · letters | 141 | 22 | 2 | 31/360 | 3/4 |
| 24 · combined | 158 | 1 | 6 | 18/360 | 3/4 |
| 31 · whole | 206 | 1 | 6 | 20/460 | 0/1 |
| 31 · letters | 189 | 21 | 3 | 31/460 | 1/1 |
| 31 · combined | 204 | 2 | 7 | 19/460 | 1/1 |

The combined reader recovered 三体石经, 古陶文 and both appearances of 秦简文. It failed on 说文「古文」. It corrected all three prior misstatements but made three others, including reading a border as a vertical bar. The combined reader gained eight hits and lost seven. It therefore failed the [original decision](design.md) to reduce incorrect claims and preserve at least 360 correct readings. Keep the character reading available for inspection separately from the whole-label estimate.

The median cost through caption and letter recognition was 62.5 and 66.2 ms per page on one CPU, excluding orientation, form localization and subject recognition. The grouped CTC computation opened a mean of 6.16 and 5.51 out of 176 class groups. One crop required every group. [Predictions](freeze.json) · [Counts and errors](result.json) · [Partition](../../../../../radial/stream_imprint.py) · [Scoring](../../../../../radial/stream_letter.py) · [Recount](../../../../../research/grade_stream_print_label.py).
