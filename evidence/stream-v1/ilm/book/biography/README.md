# Reading a biography on a whole encyclopaedia page

The visual question is whether a reader can return an entry's heading and birth year when given the person's ordinary name. Headings in this edition put the surname first. The person may be absent. Several biographies and many other dates can occur on a single page.

## What the page allows

On **1,211 of 1,385 training entries** both printed regions can be located by short intervals of the automatic glyph stream. This is a measurement with known coordinates. A reader has to choose the intervals using just the photographed page and the pictured question.

| Partition | People | Pages | Connected groups | With another entry | Printed year unseen in training |
|---|---:|---:|---:|---:|---:|
| Fit | 1,385 | 673 | 632 | 1,063 | — |
| Development | 292 | 150 | 140 | 210 | 24 |
| Test | 315 | 169 | 165 | 229 | 24 |

The [source procedure](sources.md) used 2,141 of 2,146 pages in the supplied *Britannica Concise Encyclopedia*. Five earlier inspected pages were excluded. It found 2,000 entries before removing eight ambiguous full names. Applying the [same roster](sources.json) to all methods leaves no shared page number, normalized full name or surname between partitions. Two absent names per partition differ in length from the paired name by one cell. The rest are length matched. Answers concern what this edition prints. Editorial addresses, queries, scans and source-specific training records are private.

## Why display coordinates matter

The [original check](optical.json) admitted no camera. [Visual inspection and diagnosis](baseline/protocol.md) revealed a shared defect in the geometry of a rotated PDF. The line extractor had placed all 1,385 year centres over ten pixels below the positions measured from the original glyph drawing commands. The mistake survived a second implementation of the interval search because both implementations used the same reference.

We [computed em rectangles](../../../../../radial/ilm/baseline.py) from the displayed origin, writing direction, size, ascent and descent of **both** fonts. All 23,403 heading marks and 5,540 digits agreed with the [separate drawing trace](baseline/references.json) to within 0.00011 pixel. The fraction of pixels darker than mid-grey in the reference dates increased from 10.6% to 15.6%. Inspection of the first four training lines confirmed alignment on the upper and lower portions of the digits. A first repeated call to the installed PDF trace engine under Python 3.10 aborted before a receipt was produced. An isolated Python 3.12 reader using the same stable-ABI wheel passed 32 repeated fixture comparisons and produced the complete drawing check.

## Which intervals were available?

On the same original grayscale pages at a nominal width of 1,600 pixels, reuse the original camera cells. A localization must contain the vertical centre with at least half overlap by area and horizontal extent, measured as intersection over union. The digit check requires that the union of actual selected cells contain each of the four digit centres. Isolation further excludes other printed character centres from that line.

| Camera | Both localized | All digit centres | Isolated date | Both localized and date isolated |
|---|---:|---:|---:|---:|
| Phase | 1,182 | 1,360 | 1,182 | 1,180 |
| Adjusted phase | 1,211 | 1,365 | 1,211 | 1,209 |
| Rate | 1,182 | 1,367 | 1,046 | 1,045 |
| Adjusted rate | 1,211 | 1,370 | 1,073 | 1,072 |

All four views passed the [original thresholds](optical.md). Adjusted phase wins the specified tie break. The [second calculation](baseline/geometry.json) verified the [totals](baseline/optical.json) and 248 interval placements on 24 leaves. The first four qualifying examples and four misses were checked against original pixels. Errors cluster by page. On 44 leaves the entire stream contains at most ten cells and all 99 entries are unreachable. On 80 leaves none of the 157 people are reachable as a pair. Those pages remain in the experiment.

The [paired reader study](pairs/protocol.md) tests recognition and refusal separately from these geometric checks. It keeps the corrected references outside the inference path. A qualified input pipeline alone gives no evidence of answer accuracy.
