# What survives an automatic cut?

On 33 unmarked pages of John Ayto’s *Word Origins*, a small optical reader located and correctly labelled **50,749 of 51,063 eligible letters**. It returned all the letters of **1,209 of 1,432 lines** in the right order. A letter can match while a nearby character is missing. This is a test of individual crops on familiar printed pages. It says little about understanding an entry or recognizing a historical form.

## Two ways of placing a boundary

The [reader](../optics/README.md) runs once per page. In [one layer](../../../radial/stream_capture.py), the gap between CTC emission centres defines a range of candidate vertical cuts. The new rule minimizes ink crossing the cut with a small squared penalty for moving away from the midpoint. All the original image regions stay available, including ink outside the emitted rectangles. There are no extra learned parameters. We [specified the choice](../capture-plan.md) before the comparison. The 32 development pages selected the new rule with 44,122 geometry matches against 44,093 for midpoints out of 44,351 letters.

| On the other 33 pages | Interval matched | Also correct letter and case | Lines in order |
|---|---:|---:|---:|
| Midpoint | 50,734 | 50,709 | 1,178 |
| Ink cut | 50,774 | 50,749 | 1,209 |
| Ink cut from next page | 23,327 | 1,392 | 0 |

An interval must cover the reference vertical centre and reach 0.5 horizontal intersection over union. We match predicted intervals to reference letters one to one. The line test compares only letters, including order and extras. Whitespace and punctuation are outside this score. Eligible lines are dark, horizontal, 12–57 characters long and restricted in font size, width, position and alphabet by the [PDF reader](../../../research/check_stream_capture.py). The next-page control uses the same printed layout, so coincident location alone is weak evidence.

The gain in geometry recall is small, **0.078 percentage points** (paired 95% page bootstrap interval 0.046–0.111). It improves on 21 pages and declines on three. The rule leaves 289 letters unmatched on geometry and another 25 without the right letter at the right location. Of 50,814 proposals centred within the eligible lines, 50,749 have a matching letter. Median cut time on one CPU core increased from 0.246 to 0.315 s, after 8.45 s for the full page reader.

## Preserving an unknown image and reading it are different tasks

The first 256 cells from each test book page, **8,448 cells**, survived a round trip through geometric frames, pixel checks and visual addressing. This only establishes the integrity of the emitted crops. The union of the rectangles covered 13,585,647 of 13,661,628 thresholded foreground pixels across the pages. The caller can request the uncovered plane separately.

| Previously evaluated images | All emitted cells checked | Exact complete readings |
|---|---:|---:|
| English columns | 10,260 | 60/60 |
| Chinese columns | 3,255 | 60/60 |
| Chinese vertical | 3,255 | 60/60 |
| Hanziyuan strips | 734 | 43/180 |
| OBIMD strips | 687 | 112/180 |
| EVOBC strips | 708 | 53/180 |

All 18,899 cells in these 720 composed examples passed the same transport checks. The optional text projection agreed with the optical reader on every example, including its errors. It reads only 208 of the 540 historical strips exactly. A display can preserve the original shape while a model proposes the wrong reading.

The [development](dev.json), [test](test.json) and [sequence](sequences.json) records give hashes, page scores, resource measurements and links to the pinned inputs. The private archives contain the original cases. The [open-cell study](../open-glyph-plan.md) addresses unfamiliar photographed signs separately.
