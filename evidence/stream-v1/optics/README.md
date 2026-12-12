# Reading unmarked pictures

The same [locked image layer](../optical-lock.json) takes full-resolution images and outputs an ordered stream. A user supplies no crop, text direction, script, angle, location or answer. The system makes those decisions from pixels. Its 6,923,265 learned parameters cover both ordinary type and identification of historical Chinese forms. Boxes are image geometry, and should not be interpreted as dictionary entries.

## Printed pages and lines

Whole-page tests used 149 uncut pages from the books and 180 controlled page layouts. All 180 **typeset** examples retained the full text, including whitespace. For **original** pages the annotations identify particular items. A hit needs a line intersecting the labeled area with the requested text. Of 413 items, 322 met this criterion. Searching the whole output found 336. Rotating the images one place within the same book yielded zero area hits and seven whole-output hits. Median times per image on one CPU thread were 0.15 s for typeset pages and 3.43 s for original pages.

| [Book group](../pages-test-steady.json) | Items in the labeled area |
|---|---:|
| Ayto | 113 / 144 |
| Jin, roots | 63 / 80 |
| Jin, affixes | 76 / 80 |
| Dou | 24 / 32 |
| Illustrated | 6 / 15 |
| Thousand | 20 / 32 |
| Evolution, volume 2 | 13 / 20 |
| Evolution, supplement | 7 / 10 |

The [50 real English forms](forms.md) provide a different test. Mean word F1 was 59.53% compared with 20.43% on the earlier camera. Of 1,440 multiword fields, 620 had every labeled word located uniquely and in order. Form contents and the original book scans stay private.

On [717 held lines](steady.json), both versions recovered 472 exactly and 529 after removing whitespace. Under [simulated capture changes](../roll/test-steady.json) including camera roll, the new reader recovered 424 exactly versus 224 for the earlier one. With whitespace removed it recovered 467 versus 274. Normalized character error fell from 34.32% to 9.59%. The paired 95% interval for the change in normalized exact rate was +23.43 to +30.40 percentage points. The median time per altered line rose from 53 to 139 ms.

## Historical ink

| [Reserved single-image set](short.json) | Exact reading | Median CPU time |
|---|---:|---:|
| Hanziyuan | 1,690 / 2,514 | 11.9 ms |
| OBIMD | 1,738 / 1,967 | 12.7 ms |
| EVOBC | 6,738 / 9,220 | 11.8 ms |
| Historical, combined | 10,166 / 13,701 | 11.9 ms |
| Modern controls | 1,572 / 1,598 | 21.4 ms |

The denominator counts source occurrences. On 1,958 historical images selected for simulated capture changes, exact readings fell from 1,429 to 1,404. One clean modern image was routed to the single-sign classifier in error.

[Composed strips](series.json) place actual historical sign images in synthetic horizontal or vertical sequences. The group labels test identity and order. The adjacency carries no claim about an authentic inscription. The reader localized all signs in 489 of 540 images at intersection-over-union ≥ 0.5. It recovered every character in 208 images, compared with zero under the previous single-sign route, and zero when paired with another target. Success fell with length, from 71/135 at two signs to 26/135 at six. The edit rate was 33.48% over 2,025 characters. A good crop is insufficient to identify the mark.

## Verification

[The recount](recount.json) starts from stored outputs and original inputs. It uses byte offsets to reconstruct code-point spans, scalar dynamic programming for sequence distances and separate geometry tests. It regenerates the altered images, historical strips and earlier wrong-image pairings. No network is loaded. The [separate form audit](forms-audit.json) recomputes spatial word matches. [Recount source](../../../research/verify_stream_optics.py) · [Release plan](../optical-release-plan.md) · [Locked collector](../../../research/evaluate_stream_input.py)

Exact grid transport is measured [separately](../tiles/README.md). The tests here quantify reading. They do not measure conversational accuracy, competence at interpreting historical inscriptions or recall of a word origin.
