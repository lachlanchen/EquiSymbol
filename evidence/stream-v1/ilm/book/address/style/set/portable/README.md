# A typeface as visual context

Do the two *a*s in *analysis* look like *n*s? With the 31-pixel italic print below, this map gives *n* the larger score. Each distinct mark must take a different letter when the set is read together. The other marks change which assignments are possible.

[Try the italic example in Chinese](https://lachlan.lazying.art/EquiSymbol/type.html?lang=zh&style=italic&key=analysis) · [Try the monospaced example in English](https://lachlan.lazying.art/EquiSymbol/type.html?lang=en&style=mono&key=glyphs) · [Offline HTML](../../../../../../../../docs/type.html) · [Protocol](plan.md) · [Evaluation](../) · [Use with a page reader](../../../../../../../../models/glyph-stream/address/)

[![Two different readings of a single italic key](analysis.png)](https://lachlan.lazying.art/EquiSymbol/type.html?lang=zh&style=italic&key=analysis)

The two examples were chosen for known errors. Move the slider to zero to keep only the input. It still supplies several different pictures. At the other end, all 26 pictures of the same print enter the assignment, without their names. No word list is available to the solver.

| Printed in | Local | Together, key alone | Together, with alphabet |
|---|---|---|---|
| Ubuntu Mono | qtyphs | qtyphs | glyphs |
| Lato Italic | nnnlvsis | analvsis | analysis |

[Original strips](examples/pixels.json) contain each output cell, including its original margins, in the order selected by the browser. The [exporter](../../../../../../../../research/collect_ilm_type_examples.py) checks the saved frames and all RGBA bytes.

These are three ways of reading the same input pixels. The readout can change without a weight update. The gain depends on extra information about the print. Identical measurements share one choice. Repeated impressions that differ by a few pixels can occupy separate slots, which can make the joint reading worse. More than 26 distinct measurements are rejected. The alphabet in this experiment is limited to a–z.

## Keep the original image

Use **Image** to open the [unsegmented line](line.png) or a previously exported frame. The [line](camera.png) is the word *glyphs* rendered with DejaVu Serif at 42 pixels with no internal marks or frame. The camera cut six pictures and both readings gave *glyphs* with zero extra examples. It is a clean raster, with no camera motion, page warp or uneven illumination. No claim about photographs follows from this check.

In **See token IDs and save glyphs**, the three PNGs store geometric frames with the original marks, the model's selected anchors and the unlabelled supporting set. Opening the original frame as an image and adding the supporting frame reproduces the joint reading. The file contains no hidden transcription. The page also accepts native token IDs. The two keys use `[70,455,1143,82]` and `[282,9641]` respectively.

```js
const eye = await TypeSpace.open()
const input = eye.tokens([282, 9641], "italic")
const result = eye.read(input, eye.collection("italic"))
const kept = await eye.frame(result.input)
const projected = await eye.frame(result.joint.cells)
console.log(result.local.letters, result.joint.letters, result.changed)
```

The same interface takes `(await eye.image(file)).cells`. A cell has an integer width and height and an RGBA byte array. A blank has no letter. Its pixels survive export. Only the measurement and assignment reach the comparison. The token codec and the address-to-name table translate at the boundaries.

## Reproduction

From the repository root with Python, Node 22 and Playwright Chromium available, run

```sh
python -m radial.build_type
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from research import check_type_tab
with TemporaryDirectory() as d:
    out = Path(d)
    (out / "letters.json").write_bytes((check_type_tab.RECORD / "letters.json").read_bytes())
    check_type_tab.RECORD = out
    check_type_tab.main()
PY
```

The [first check](letters.json) used the [registered font evaluator](../../../../../../../../research/check_type.py) on the original system fonts in a single-core worker. It refuses to overwrite the archived result. It found the same visual measurements on all 8,034 letter images from 103 font files and three sizes. The optimized and nearest-anchor maps gave the original decisions at all 66,744 letter positions over 1,236 sets per map. The complete optimal costs and margins to the next assignment also agreed. Five invalid calls were rejected. These are implementation checks on known cases.

The [browser check](interface.json) ran the 281,672-byte page in offline Chromium. It tested English at 1,248 and [352 pixels](small.png), Chinese at 1,248 and [393 pixels](phone.png), switches between picture, ID and text entry, and saving and reopening the application. Python decoded the downloaded frames and compared the original, output and support pixels. No HTTP requests or page errors were observed. The learned map occupies 13,476 bytes. Most of the file is the input codec, demonstration pictures and application code.

[Browser interface](../../../../../../../../radial/offline/type_api.js) · [Assignment](../../../../../../../../radial/offline/palette.js) · [Page packaging](../../../../../../../../radial/build_type.py) · [Independent frame check](../../../../../../../../research/check_type_tab.py)
