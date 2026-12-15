# Locating a printed character relative to the baseline

## A failed camera check

On 673 training leaves of the *Britannica Concise Encyclopedia* the [first measurement](../optical.json) and [independent replay](../geometry.json) gave the following results out of 1,385 people. Both checks used the line extractor's character rectangles, transformed by the original page rotation.

| View | Heading | Year | Both | All four digit centres | Four with no additional centre |
|---|---:|---:|---:|---:|---:|
| Phase | 1,183 | 2 | 2 | 978 | 676 |
| Adjusted phase | 1,212 | 2 | 2 | 967 | 685 |
| Rate | 1,183 | 1 | 1 | 987 | 647 |
| Adjusted rate | 1,212 | 1 | 1 | 975 | 655 |

No view qualified. The first 24 leaves (96 views) gave 248 identical interval decisions in an independent scalar calculation. Inspection covered both available positive phase examples and the first four misses. The nominal year region frequently straddled two printed lines. Even the two positive examples failed to isolate the four printed digits. The initial [training plan](../pairs/protocol.md) is blocked on those coordinates. No fit or held label inspection used them.

## Evidence of a coordinate error

On the first eligible training entry, page 16, the upright baseline of the heading and digits is the same. The original PDF has rotation 180 degrees and text direction $(-1,0)$ before display. The extracted Times-Roman rectangle extends 5.90 points towards the wrong side of the baseline. The glyph drawing trace instead places the ascent on the same side as the Futura-Bold heading. After rotation at 1,600 pixels across the page, the extracted vertical centre for the date is about 12 pixels below its drawing centre. The typical digit is only about 22 pixels high. Agreeing scalar and vector projections could not detect the shared reference error.

## Prospective correction

Use the original character address and advance horizontally. For each printed character with oriented origin $(x,y)$ on an upright horizontal line, positive ascent $a$, negative descent $d$ and font size $s$, use the full em interval

$$[y-sa/(a-d),\ y-sd/(a-d)].$$

Apply that one rule to both fonts, all other non-space printed characters on their lines, every page, and every view. Derive orientation from each original text direction and page matrix. No offset fitted to a page, year or reader output is allowed. Keep all 1,992 cases, earlier boxes, black pixels, original orientation, entries, names, splits, controls and JPEG-free grayscale page rendering. No text or box information reaches the page sensor. Eligibility remains as originally defined, including any omissions caused by the earlier extraction.

* Before recomputing any comparison, verify every labelled character on the training leaves against its independent PDF drawing trace (Unicode scalar, physical origin, directed ascent and descent, horizontal advance). Report missing matches, outliers and coordinate errors at the final image scale. Resolve multiple records only by their original identity, never by the measured camera. Require a unique physical match for all training labels within 0.1 pixel, or resolve the discrepancy explicitly before reuse. Compare foreground ink density at the original and corrected positions independently of the sensor. Inspect the first four training lines with both box sets in the original pixels.
* Apply the original [view ranking and thresholds](../optical.md) to the fixed training layouts, retaining the earlier loss. Run the explicit, scalar interval check on the original prefix of 24 training leaves again with the corrected references. Preserve the original 96 camera replays. Inspect the first four corrected successes and misses if available. No new sensor fitting. Any receipt must bind both earlier checks, this protocol and the identical layout archives.
* If a view qualifies, the [two-field training study](../pairs/protocol.md) may proceed only on these corrected targets. Freeze the course and repeat the same reference verification for the remaining labels only after *all* model outputs have closed. If the camera still fails, diagnosis and a new prospective measurement are required. No replacement of earlier measurements.

One CPU, 5 GiB, no swap, at most 90 minutes per geometry phase. Document every failed verification. The source and reference illustrations remain private.
