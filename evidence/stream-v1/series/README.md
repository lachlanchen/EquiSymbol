# Reading several historical signs from one image

The [automatic reader](../../../radial/glyph_series.py) tries several counts of nearly regular cells on the long axis, with division points in visible gaps. It retains a run only when the existing learned script, isolation and character evidence supports a series. It returns a separate ink rectangle, predicted writing system and five choices per sign along with the Unicode stream. The reader takes pixels alone. No new trainable parameters were required.

The [development set](dev.json) contains 540 horizontal and vertical strips constructed with 2,025 disjoint source drawings. **The arrangements are simulated.** The characters have no intended sentence meaning and each source collection has separate strips. They test segmentation and recognition on new renderings. They cannot establish reading of unsegmented inscriptions. [Protocol](../series-plan.md) · [Reconstruction](../../../research/stream_series.py)

| Source drawings | Strips | All boxes localized | Whole sequence correct | Edits / characters |
|---|---:|---:|---:|---:|
| Hanziyuan | 180 | 144 | 52 | 363 / 675 |
| OBIMD | 180 | 180 | 116 | 79 / 675 |
| EVOBC | 180 | 162 | 66 | 247 / 675 |
| All sources | 540 | 486 | 234 | 689 / 2,025 |

The previous reader and the exchanged-strip control each had zero complete readings. The whole-sequence gain was 43.3 percentage points with a paired 95% interval of 39.3 to 47.6. The edit count fell from 3,696 to 689. Edit distance can exceed the number of characters due to insertions. A successful geometry check requires a box at every position with intersection over union of at least 0.5. A correctly localized shape may still receive an incorrect character.

All 488 proposed series used the intended axis. Complete readings were 80, 69, 52 and 33 out of 135 at lengths two, three, four and six. There were no additional series calls among 13,707 isolated historical examples or 4,257 modern images, lines and pages, including 1,595 simulated captures. Median single-core response time fell from 141 to 27 ms on these strips. The script rule shares the existing weights. The complete optical model with small-print calibration has 6,923,265 parameters.

The first measurement reached the archive step but could not serialize a floating-point coordinate type. Converting NumPy scalar values in the ledger allowed a fresh run on the same ordered images. No inference rule changed. As in the [source study](../heritage-plan.md), identical normalized shapes are excluded across the sign split, while other examples of the same character and similar drawings may occur.
