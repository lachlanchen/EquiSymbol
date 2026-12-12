# Reading direction on dense pages

The [first pass](../deployed-ink-dev.json) turned ten of 32 upright pages of the English dictionary sideways. A small window taken after shrinking the full page can leave only a few pixels per letter. The [new observation](../../../radial/glyph_sheet.py) locates ink coarsely, then reads patches from the original pixels at two scales. It uses the same learned weights. The 728 smaller development images and 180 layout examples were outside the new branch by geometry. They retain their original decisions.

### Direction and local recovery

On the same 156 sheets presented in all four rotations, correct direction increased from 360 to 596 out of 624 views. This count includes the upright pages, where it rose from 141 to 156. Views of the same sheet are dependent. The [direction record](direction.json) gives separate counts for every rotation.

We then read the original upright pages without supplying any boxes or names to the model. The table counts target strings in the lines predicted at the addressed location. For the two Jin books the target is an edited headword. For the five Chinese scans it is an earlier machine transcription. The [scoring procedure](../pages-plan.md) differs for digital lines and headings.

| Source | Pages | Targets | First pass | Local patches |
| --- | ---: | ---: | ---: | ---: |
| Ayto | 32 | 144 | 66 | 110 |
| Jin, roots | 22 | 80 | 30 | 68 |
| Jin, affixes | 21 | 80 | 48 | 75 |
| Dou | 18 | 32 | 28 | 28 |
| Illustrated origins | 17 | 28 | 8 | 8 |
| Thousand characters | 20 | 32 | 19 | 19 |
| Evolution, second edition | 16 | 18 | 8 | 9 |
| Evolution with supplement | 10 | 10 | 8 | 9 |
| **Combined** | **156** | **424** | **215** | **326** |

The [second pass](decision.json) changed the angle or flow decision on 42 pages. The other 114 retained the same deterministic downstream inputs and predictions. Exchanging each page with the next one of the same book retained zero addressed strings in either pass. The change met the [development rule](../sheet-scale-plan.md). Most of the 111 additional matches came from the English editions. Dense illustrated scans remain difficult. These observations concern selected lines and headings, and give no estimate of complete page accuracy. The [comparison script](../../../research/assess_sheet_scale.py) reads the private, hash-checked pages locally.
