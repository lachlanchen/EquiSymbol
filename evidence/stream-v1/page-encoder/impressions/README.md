# Choosing a whole drawing from predicted ink

A faint picture can be informative. The [visual restorer](../) predicted 256 greyscale values for each missing character, and its reader recovered 8,170 names from 11,936 such drawings. None of the drawings matched all 256 reference bytes. A classifier trained on the pictures recovered 8,345 exact impressions. Its input was the finished drawing alone. This separates two reasons for an unrecognizable answer. The ink may be blurred, or the model may have guessed the wrong character.

| First ideograph transitions relative to nearest ink | Original prediction | Nearest | Learned dense | Four symbols |
| --- | --- | --- | --- | --- |
| First gain for both classifiers | <img width="64" height="64" src="examples/5ec693200a14b386abbc3861ebd13b941b9e98216a1b7b8602ed4666971d2c6b.png" alt="Generated glyph 5ec6"> | <img width="64" height="64" src="examples/0c59b5036e7fdddc449882325133833034e12cea5fed4fe2b2da18bee771c0b0.png" alt="Generated glyph 0c59"> | <img width="64" height="64" src="examples/0ab1d9d9333fc05ebb81d21e5550f44810863142f2681e085bcd51c94c5a5d93.png" alt="Generated glyph 0ab1"> | <img width="64" height="64" src="examples/0ab1d9d9333fc05ebb81d21e5550f44810863142f2681e085bcd51c94c5a5d93.png" alt="Generated glyph 0ab1"> |
| Only loss for four symbols | <img width="64" height="64" src="examples/8c4729656027512b968beff64a67aa14924a0bcdd46108dfb35d5858ce7bc9dd.png" alt="Generated glyph 8c47"> | <img width="64" height="64" src="examples/716247bb9759d2ce543dd84ef04fc0c4d3c72dbd4607ad899ed9ad6e627b66e7.png" alt="Generated glyph 7162"> | <img width="64" height="64" src="examples/716247bb9759d2ce543dd84ef04fc0c4d3c72dbd4607ad899ed9ad6e627b66e7.png" alt="Generated glyph 7162"> | <img width="64" height="64" src="examples/9bdbedeb71f8aebbcb9687a1e1149221ed7e290c6118b14cdf7a592d461b5094.png" alt="Generated glyph 9bdb"> |

These are the original 16 × 16 predictions displayed larger. In the second row a fairly clear 的 becomes 或. Returning both predictions lets a reader see the error. There were no dense losses to nearest ink on the ideographs. Across the full alphabet there were 32.

## Restoration from the same gaps

The [source selection](sources.json) admitted 1,365 development candidates. A scan of the 13 training collections rejected 360 for shared 47-position runs after normalization. The per-collection cap left 746 passages from 12 collections. The early books had no available development windows after earlier reservations. All 13 collections contributed to training. The scan does not exclude shorter overlaps. Each passage contributed eight gaps of varying length for a total of 16 hidden positions. The [protocol](design.md) fixed the choice and the [prediction archive](freeze.json) preceded the [score join](result.json).

| Answer | Exact pictures / 11,936 | Exact names / 11,936 | Exact ideograph pictures / 3,408 | Entire gaps correct in pixels / 5,968 |
| --- | ---: | ---: | ---: | ---: |
| Original drawing | 0 | 8,170 | 0 | 0 |
| Nearest squared distance | 6,796 | 6,968 | 165 | 3,380 |
| Frozen name scores on the bank | 1,629 | 8,203 | 461 | 533 |
| Dense picture scores | 8,345 | 8,341 | 1,298 | 4,112 |
| Four symbols | 8,284 | 8,280 | 1,242 | 4,085 |

All hidden pictures were present among 48,348 training impressions. At 3,337 hidden positions more than one training name shared the reference picture. The names column reads the output with the fixed interpreter. Neither column measures whether a reader understood the passage. On 11,936 *visible* positions the corresponding exact picture counts were 0, 11,155, 2,898, 11,821 and 11,812. The original reader recovered 11,886 visible names, more than either learned print view. Printing over supplied cells would destroy evidence. The interface changes only the requested gaps.

### Accuracy, calibration and cost

The two learned heads both cleared the criteria against nearest ink. For the dense head the net gain was 1,581 wins less 32 losses, with a paired 95% interval of +12.25 to +13.72 percentage points. On ideographs the interval was +31.17 to +35.47 points. Name accuracy also rose relative to reading the raw drawing, by 264 gains less 93 losses. Intervals use 10,000 paired draws of paragraphs within collections.

With four symbols the paired interval relative to dense was −0.78 to −0.25 points overall. On ideographs, 48 wins and 104 losses gave −2.39 to −0.92 points, crossing the preset −2 point margin. The short code also spent more bits on the correct picture, 3.033 versus 2.289 overall and 8.293 versus 5.763 on ideographs. The [mathematical note](mathematics.md) explains the restriction that follows from sharing four scores, even when every bank entry has a unique code. The dense view is the optional release.

| Increment to the same page model | Dense | Four symbols |
| --- | ---: | ---: |
| New trainable parameters | 12,820,700 | 624,508 |
| Total including eye and name reader | 52,511,473 | 40,315,281 |
| Additional weight file in bytes | 51,283,608 | 2,498,840 |
| Impression bank in bytes | 12,377,088 | 12,377,088 |
| Fit wall seconds, one RTX 4090 D | 176.4 | 503.4 |
| Peak allocated GPU bytes | 2,296,493,568 | 2,126,179,328 |

The new learned layer shrank 20.53-fold. Including the shared 39,690,773 parameters gives a 1.30-fold ratio. Both fits expand a full distribution over 48,348 distinct pictures. Training the small classifier took longer. Both used the same [extraction](preflight.json) of 37,610,541 hidden and 6,268,043 visible sites and 16,384 optimizer steps. See [dense](fit-dense.json), [four symbols](fit-compact.json), [paired counts](comparisons.jsonl.gz) and the [next comparison](short/design.md).

## Reproduce on a machine with the trained weights

```bash
python -m radial.clarify_glyphs --text '甲□文主要刻在龟甲和兽骨上。' --marker □ \
  --release 87904df9e7125aa780c67b72cfe16d60cd6ed55de8fd062eb21cdf24ef0454ef \
  --output /tmp/print-example
```

Use a new output directory. The command requires the authenticated [page checkpoint](../fit.json), the trained dense weights and the original impression bank. Their digests are published. The large local training assets do not travel with the evidence. The two output directories retain the generated strips and full pages. Supply `--frames` and zero-based `--holes` to start with a picture stream, or use `--pictures-only` to leave off character interpretation and packet export. These fixed-alphabet prints cannot invent a new historical form. Unnamed source pictures can pass through in full colour.
