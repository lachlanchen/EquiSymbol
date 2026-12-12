# Composite photographs for open glyphs

All 68 numbered photographs in the [source manifest](sources.json) were available from the [Cuneiform Digital Library Initiative](https://cdli.earth/). The original annotations come from [Dencker et al.](https://doi.org/10.1371/journal.pone.0243039) at [revision 77d8e034](https://github.com/CompVis/cuneiform-sign-detection-dataset/tree/77d8e034861012fa55ba2a1d1a748b3b94ef9a37). Of 4,663 training and 3,446 test signs with numerical labels 1–240, 3,255 and 2,900 had a matching six-digit CDLI P-number. The remaining records lack this form of address. The [source rule](../open-glyph-plan.md) applies before prediction.

| Partition | Tablets | Numbered signs |
|---|---:|---:|
| Training | 31 | 3,080 |
| Development | 7 | 175 |
| Reserved test | 30 | 2,900 |

All retained annotations fit the dimensions of their respective photographs. All test centres lie inside the 51 annotated views. The 214 training signs without a segment use their individual annotated rectangles. They count towards the area inventory in the receipt. The unit of sampling is the whole tablet. The inputs are unmarked images. No photos or crops are redistributed. Use is subject to the [CDLI terms](https://cdli.earth/terms-of-use) and restricted here to local noncommercial research.

[Source and split construction](../../../research/stream_tablets.py) · [Visual interface](../../../radial/stream_folio.py)
