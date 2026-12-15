# See what a question changes

[English](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry) · [中文](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=zh&sample=river) · [Matched control](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry&model=detached) · [Save the single HTML file](../../../../docs/ilm.html)

A single [trained reader](../../../../models/glyph-stream/prediction/) serves two purposes. The quotation is its choice of original ink on the complete page. Move the slider to cover a block. The bottom panels predict the change in the hidden states from showing the question. Press **Reveal and compare** to check those predictions against the two complete readings. The figure uses unit vectors. The downloaded file contains unscaled vectors, zero-based addresses and a model identifier.

| A short answer | A wrong answer |
|---|---|
|[![English example](ferry.png)](ferry.png)|[![Chinese example](river.png)](river.png)|
|When does the ferry leave? The reader selects *noon*.|小李从哪里出发？ The reader selects 春天 (spring), a season. The passage names 武汉 (Wuhan).|

Both examples were written to exercise the interface and are ungraded. The [phone capture](phone.png) shows the output on a two-line page supplied as a single image. The selection includes the Moon and the rest of its clause. Each reload runs the selected weights locally. Browser fonts and segmentation can change the result. The model always selects an interval.

## Use the browser as a library

The running page exposes `window.ILM`. Changing the selector replaces the object. Existing references continue to use the original weights. Each model has one 381,666-parameter visual reader and a 16,704-parameter prediction head. Effect trains the reader through prediction. Detached prevents that gradient reaching the reader. Neither model is selected by the examples. The [comparison](../) uses all three registered seeds.

```js
const m = window.ILM
const question = "When does the ferry leave?"
const passage = m.text("The ferry leaves at noon.")
const answer = m.read(question, passage)
const where = m.address(answer.code)
const preview = await m.png(answer.glyphs)
const saved = await m.frame(answer.glyphs)
const restored = await m.image(saved)
const tokens = m.tokens(m.project(passage).ids)
const joined = m.stream("First ", tokens, " then ", restored.cells)
console.log(where, answer.projection, m.project(joined))  // last value is null

const sites = [20, 21, 22, 23]
const redacted = passage.map((g, i) => sites.includes(i) ? null : g)
const forecast = m.inspect(question, redacted, sites)
const checked = m.inspect(question, passage, sites, true)
console.log(forecast[0].predicted, checked[0].cosine)
```

* A glyph has positive integer `width` and `height` through 128 and a row-major byte array `rgba`. Pictures with no names can be inserted directly. A caller-supplied label never gives such a picture a spelling. Changing a pixel of a typed cell invalidates its spelling.
* `image(file)` accepts a PNG, WebP or JPEG Blob. It returns cells, an observed segmentation route and available boxes. A saved frame carries original RGBA bytes, including those under transparent pixels. No labels are embedded. Ordinary photographs use a lightweight layout filter and may split or merge letters.
* `tokens(ids)` takes native content IDs. A second argument `"utf8"` accepts bytes or `"bytes"` takes Base64 strings for byte pieces. `project(cells)` re-encodes the selected text only when all spellings remain available. A glyph can cross a token boundary.
* The two fields together permit 960 positions. A read returns up to 96 consecutive marks. The balanced address packet has 288 bytes. Each forward pass sees the whole entered sequence. The [Python interface](../../../../models/glyph-stream/prediction/) also supports longer pages with overlapping windows.
* `inspect` uses an ordered set of zero-based passage positions. A covered mark may be completely absent. The optional visible comparison needs the original marked positions to be present. Removing pixels here cannot undo information conveyed by a prior segmentation decision.

## Verification

[Build](edition.json) · [Per-coordinate comparison](numerical.json) · [Offline interaction log](tab.json)

A disconnected Chromium tab ran both models on the same examples, used an unsegmented image, switched type and controls, saved vectors and verified frame and address round trips. The [browser check](../../../../research/check_ilm_tab.py) also passes an invented mark with a false text label and nonzero color beneath a transparent pixel. Its bytes survive and its projection stays empty.

On 14 checks covering 68 positions, removing the hidden originals entirely preserved every forecast bit. Both implementations chose the same address on all 14 examples, including two layouts at the size limit per model. The largest feature or cosine discrepancy was 0.01077 using independent thumbnail filters and 0.00000275 or less with identical thumbnail input. The component filters differed by at most one gray level. These are software checks on constructed inputs. Accuracy on arbitrary pages is unknown.

To rebuild, use a C++17 Clang toolchain with WebAssembly SIMD, wasm-ld or rust-lld, Python with the project dependencies, Node 22, and Playwright with Chromium. Use a fresh checkout or separate output folder for new numerical receipts. The [numerical check](../../../../research/check_next_reader.py) refuses to overwrite its original record.
