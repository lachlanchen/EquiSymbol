# One printed shape can cover several characters

The sample string `Å office • 甲骨文 • العربية • हिन्दी • cầu` occupies 40 Unicode scalars. In the measured Noto faces it has 35 extended graphemes, 36 font glyphs and 33 independent image cells. The three letters `ffi` in `office` share a cell. Each Arabic letter keeps the shape it took in the word. The grid lists cells in **logical sequence**, including Arabic. A continuous line in normal reading order is a different view.

![A mixed-script passage in the original 33 cells, with the ffi ligature grouped](page-000.png)

Run the commands from the repository root. This Linux renderer needs PangoCairo 1.50 or newer and fonts for the chosen scripts. The original run used Pango 1.52.1, Cairo 1.18.0, Noto Serif, Noto Naskh Arabic, Noto Serif Devanagari and Noto Serif CJK SC. Results can change with fonts and shaping libraries.

```sh
python -m pip install -r requirements-shaping.txt
python -m radial.shape_glyphs --text 'Å office • 甲骨文 • العربية • हिन्दी • cầu' --output sample
python -m radial.read_glyphs --stream sample/page.eqg --output received
python -m radial.read_glyphs --frames sample/page-000.png --pictures-only --output received-ink
```

All three files carry the same 33 drawings. The example went through [the framed PNG](page-000.png), [the HTML sheet](page.html) and [the EquiSymbol packet](page.eqg). All 33 drawings were outside the receiver's exact character table. They returned byte for byte, with a common visual SHA-256 of `bc5a9ecd0f663e8fc444dc7b9aa3fe95ce00c951f58606dcfc39ccb9376bb2a1`. This checks transport. Reading an unfamiliar language requires a separate test.

The [shaper](../../../../../radial/stream_shaping.py) takes cuts shared by a [Pango shaping cluster](https://docs.gtk.org/Pango/struct.GlyphItemIter.html) and a [Unicode grapheme boundary](https://www.unicode.org/reports/tr29/). Standalone invisible formatting controls attach to a neighbour. ASCII line breaks and tabs use space ink. The shaper rejects missing typefaces and fields with no usable units. A scan or a supplied image cell can carry a drawing missing from every installed font.

The text owner can call `shaped.recover(start, returned_cells)` on an unchanged selection. It checks every cell and uses the source positions. For example, precomposed Å and A followed by a combining ring gave identical ink with different source commitments. Neither the Unicode spelling nor the original offsets are sent. A recipient with pixels alone cannot distinguish these spellings. For an unencoded drawing the image itself is the answer.
