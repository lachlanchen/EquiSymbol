# Showing a reading beside the original mark

The workstation reader now attaches a tentative reading to **12,869 of 22,134** automatically cut glyphs in a repeated test of historical Hán-Nôm print. Of those names 12,457 were correct (96.80%). The other 9,265 crops remain in reading order as pictures. All 22,134 remain available as model inputs and outputs even if every label is hidden.

The [camera](../) did not change in this comparison. It still proposes the same 17,032 correct readings if forced to label every mark. We changed only when to disclose its guess. All five candidate masks carry the exact same address packet and page fingerprint.

## Why a high threshold showed so few names

Measuring a reading at a particular place requires two things to go right. The location must match a reference box in reading order. The reader must also identify the character. On [25 development pages](material.json), only 4,580 of 5,426 proposals had an ordered match. Of the 403 errors in the highest scoring half of the proposals, 366 had no matching location. The [earlier rule](../../comparison.md) counted all these errors against the reader while choosing cutoffs.

For [calibration](calibration.md) we separated the two questions. We used the raw cosine plus twice the lead over the closest alternative. We chose a single threshold on **matched development marks**, with targets of 97% precision overall and 91% at supplementary positions and at least half of the correct supplementary readings retained. The [resulting cutoff](choice.json) was 0.7366308569908142. Of 3,350 proposals above it on development, 2,822 were correct and 441 had no match. Counting those proposals as errors lowers apparent precision from 97.01% to 84.24%. A page with unreliable layout can still yield a confident wrong answer.

## Checking all returned labels

At evaluation we included unmatched crops as errors in overall precision, as [specified before the new analysis](design.md). Only 16 of 12,869 disclosed readings lacked an ordered match, far fewer proportionately than on development. The four groups have different books, page counts and type. Readers should treat the rates as descriptive of this material. We counted supplementary positions (codes above U+FFFF) when the reference could be aligned. Of 2,871 such readings that could have been right, 1,808 survived (62.97%).

| Development rule | Names shown | Correct names | Correct at named supplementary positions |
|---|---:|---:|---:|
| Original | 115 | 114 | 94 / 94 |
| 95% aligned | 15,135 | 14,245 | 2,229 / 2,558 |
| 96% aligned | 13,813 | 13,225 | 1,983 / 2,212 |
| **97% with supplementary criteria** | **12,869** | **12,457** | **1,808 / 1,972** |
| 98% aligned | 11,076 | 10,847 | 1,470 / 1,561 |
| 99% aligned | 8,329 | 8,235 | 954 / 999 |
| Always show | 22,134 | 17,032 | 2,871 / 4,808 |

We [saved all masks](freeze.json) before [joining the annotations](result.json). The four extra thresholds describe sensitivity. The 97% rule was fixed before this join. All three conditions passed for the selected threshold. An [independent implementation](verification.json) rederived all five cutoffs, checked every box alignment and recorded address, and recounted the seven rows in each work group.

| Pages | Right / displayed | Right / named supplementary |
|---:|---:|---:|
| 71 | 6,983 / 7,246 | 1,067 / 1,168 |
| 22 | 2,416 / 2,450 | 171 / 178 |
| 18 | 2,881 / 2,991 | 532 / 586 |
| 1 | 177 / 182 | 38 / 40 |

## Read a whole page or reopen a glyph stream

On a workstation with the trained files, supply an upright page of vertical print. The layout model proposes the locations and their reading order. The same command accepts its unlabelled `page.eqg` directly.

```sh
python -m radial.stream_nom_page page.png --out reading --lang en \
  --verified ba7336856c6daa353ab8c33540016f4f581313753abe4d7714d4bc03340f5ad2
```

Open `reading/ink.html` locally. The file carries each crop as its own RGBA image. Two independent controls show readings and reveal uncertain candidates. `readings.json` retains the page rectangles, the address packet, confidence margins and the original stream fingerprint. In the studio, open `/pages`, load a page and use the same two controls. The unlabelled stream can enter the model again with every reading hidden. See the [browser and command-line check](browser.json).

The 14-column page in the browser check produced 187 original crops. The calibrated reader showed 89 candidates where the earlier one showed none. The browser and terminal returned identical portable pages. Re-importing the stream reproduced every reading. Its [earlier fingerprint](../browser.json) also matches with all names hidden. See [source documents and rights](../../../material.md). The underlying photographs and fitted assets stay local.
