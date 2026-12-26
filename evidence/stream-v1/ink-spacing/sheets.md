# Read the marks in a reply

[Original packet](../reading-edition/samples/water.eqg) · [Original proof](../reading-edition/samples/water-proof.png) · [Smaller grid](water/close/sheet.png) · [Paragraph](water/paragraph/sheet.png) · [Original question and decisions](../reading-edition/samples/water.json)

![The actual explanation and two original drawings reflowed from the returned packet](water/paragraph/sheet.png)

The bracketed images are the [oracle](https://commons.wikimedia.org/wiki/File:水-oracle.svg) and [seal](https://commons.wikimedia.org/wiki/File:水-seal.svg) drawings of 水 in the source entry. Both are public domain. The reader chose the drawings from the entry and generated the wording. It calls the lines vertical and the shape rounded. The picture choices can be checked against the entry. Its explanation is a model output.

The [smallest sheet](water/close/sheet.png) spends 184 merged positions at native size. It breaks “earliest” across two lines. A reader can instead choose the 286-position paragraph above. It favours the blank shapes between words over narrow internal cuts, and prefers widths up to 704 pixels. That option trades area for grouping and has no minimum-area claim. It can still split long strings. Both forms store the same 279 marks.

## Use a folder as the reversible print

```sh
python -m equisymbol.space_glyphs --glyphs evidence/stream-v1/reading-edition/samples/water.eqg --paragraph --out water-reading
python -m equisymbol.space_glyphs --sheet water-reading --out restored.eqg
cmp restored.eqg evidence/stream-v1/reading-edition/samples/water.eqg
```

Omit `--paragraph` for minimum area or use `--grid` to keep all the side columns. Keep `sheet.png` and `cuts.json` together. The supplied PNG can also be opened by ordinary image readers. Only the pair carries enough information for the inverse operation. A new glyph can have no name. Preserve the alpha channel even when a cell appears blank. For a minimal [reading desk installation](../../../ilm-reader-files.txt) include [space_glyphs.py](../../../equisymbol/space_glyphs.py) and [ink_spacing.py](../../../equisymbol/visual_dialogue/ink_spacing.py).

[All 19 replies](recovery.json) in the [open viewer](https://lachlan.lazying.art/EquiSymbol/marks.html) returned their exact canonical bytes after cutting every geometry, 57 out of 57, including the 901 original cells and three cited drawings. The fixed-cell, minimum-area and paragraph sheets would occupy 2,013, 1,454 and 1,620 merged positions respectively at native size. These are geometry counts on selected recordings. The [translation experiment](protocol.md) separately measures the positions actually sent to the reader and the accuracy of the resulting translation.
