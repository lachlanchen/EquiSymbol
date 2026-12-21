# Reading a page of results

[Original page](article.png) · [Questions specified beforehand](illustration.md) · [All writing decisions and timings](tables.json) · [Main validation study](../reading-field/)

This [page of two tables](https://github.com/lachlanchen/EquiSymbol/blob/6b863944044e051bb1c68c1aa9e4d7f9e6745113/paper/glyph-stream/nature.pdf#page=69) appeared in an earlier conversation. The numbers below can be checked directly against the printed rows. We selected this page to see whether an enlargement follows the request from one table to another. It provides no estimate of general accuracy.

1. How many Chinese drawing requests did Convolution get right? The requested value is **53**.
2. In the row Pictures first, what was the adapted cost in ms? The requested value is **63.4**.
3. In the row Action and prediction, how many signs were wrongly diverted? The requested value is **74**.
4. In the row Pictures in place, what was the Frozen Right count? The requested value is **159**.

## Complete outputs

The reader saw the same page and question in a fresh context for every cell. Each displayed reply links to the editable marks. Whole and Full report the maximum number of visual positions in a single image. Field and Variable keep an overview beside a magnified region.

Question | Whole 896 | Full 1280 | Full 2560 | Field | Variable
---|---|---|---|---|---
1 | [![Actual reply to prompt 1 by Whole 896](tables/1/whole/answer.png)](tables/1/whole/answer.eqg) | [![Actual reply to prompt 1 by Full 1280](tables/1/full1280/answer.png)](tables/1/full1280/answer.eqg) | [![Actual reply to prompt 1 by Full 2560](tables/1/full2560/answer.png)](tables/1/full2560/answer.eqg) | [![Actual reply to prompt 1 by Field](tables/1/field/answer.png)](tables/1/field/answer.eqg) | [![Actual reply to prompt 1 by Variable](tables/1/variable/answer.png)](tables/1/variable/answer.eqg)
2 | [![Actual reply to prompt 2 by Whole 896](tables/2/whole/answer.png)](tables/2/whole/answer.eqg) | [![Actual reply to prompt 2 by Full 1280](tables/2/full1280/answer.png)](tables/2/full1280/answer.eqg) | [![Actual reply to prompt 2 by Full 2560](tables/2/full2560/answer.png)](tables/2/full2560/answer.eqg) | [![Actual reply to prompt 2 by Field](tables/2/field/answer.png)](tables/2/field/answer.eqg) | [![Actual reply to prompt 2 by Variable](tables/2/variable/answer.png)](tables/2/variable/answer.eqg)
3 | [![Actual reply to prompt 3 by Whole 896](tables/3/whole/answer.png)](tables/3/whole/answer.eqg) | [![Actual reply to prompt 3 by Full 1280](tables/3/full1280/answer.png)](tables/3/full1280/answer.eqg) | [![Actual reply to prompt 3 by Full 2560](tables/3/full2560/answer.png)](tables/3/full2560/answer.eqg) | [![Actual reply to prompt 3 by Field](tables/3/field/answer.png)](tables/3/field/answer.eqg) | [![Actual reply to prompt 3 by Variable](tables/3/variable/answer.png)](tables/3/variable/answer.eqg)
4 | [![Actual reply to prompt 4 by Whole 896](tables/4/whole/answer.png)](tables/4/whole/answer.eqg) | [![Actual reply to prompt 4 by Full 1280](tables/4/full1280/answer.png)](tables/4/full1280/answer.eqg) | [![Actual reply to prompt 4 by Full 2560](tables/4/full2560/answer.png)](tables/4/full2560/answer.eqg) | [![Actual reply to prompt 4 by Field](tables/4/field/answer.png)](tables/4/field/answer.eqg) | [![Actual reply to prompt 4 by Variable](tables/4/variable/answer.png)](tables/4/variable/answer.eqg)

## Which detail went to the reader?

These are the actual cuts of the input raster, before resizing. Follow a picture to the region as one unnamed glyph. The bounding rectangles and probabilities are in the [record](tables.json). A view can miss the answer, and the overview still reaches the reader.

Question | [Fixed area](../reading-field/) | [Variable area](../optimal-view/)
---|---|---
1 | [![Original field detail, question 1](tables/1/field/region.png)](tables/1/field/region.eqg) | [![Original variable detail, question 1](tables/1/variable/region.png)](tables/1/variable/region.eqg)
2 | [![Original field detail, question 2](tables/2/field/region.png)](tables/2/field/region.eqg) | [![Original variable detail, question 2](tables/2/variable/region.png)](tables/2/variable/region.eqg)
3 | [![Original field detail, question 3](tables/3/field/region.png)](tables/3/field/region.eqg) | [![Original variable detail, question 3](tables/3/variable/region.png)](tables/3/variable/region.eqg)
4 | [![Original field detail, question 4](tables/4/field/region.png)](tables/4/field/region.eqg) | [![Original variable detail, question 4](tables/4/variable/region.png)](tables/4/variable/region.eqg)

## Try the whole page

Use the [8B installation](../shared-reader/) and start a new output folder.

```sh
python -m equisymbol.sightline_model --document --view full2560 \
  --page evidence/stream-v1/sightline/article.png \
  --text 'How many Chinese drawing requests did Convolution get right?' \
  --out first-table
```

The visual input in this test is the page. The document reader receives the question through the language alphabet. To try a visually printed question as well, choose ordinary conversation with `--sight` in place of `--document`. It uses a different request format.
