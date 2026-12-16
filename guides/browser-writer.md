# A visual writer inside one HTML file

The application reads pictures, writes a sequence of pictures and can reuse its earlier ink. It runs the [compact student](../evidence/stream-v1/page-encoder/writing/glyph-law/student/protocol.md) on a CPU using WebAssembly SIMD. The palette, font notices, camera, output drawings and network weights travel with the HTML. No question needs to leave the browser.

The [release test](../evidence/stream-v1/page-encoder/writing/glyph-law/student/browser/protocol.md) compares responses with the full Python path. [The print check](../evidence/stream-v1/page-encoder/writing/glyph-law/student/browser/press.json) covers all 28,535 printed input characters, including space and line break. Both optical images for every character agree byte for byte with the Python training press on the recorded platform. The 37,729 possible drawings include 214 with multiple readings. These checks concern image handling. They cannot establish answer quality.

The [optional page reader](browser-lines.md) locates marks in horizontal print and lets you compare proposed glyphs with the original cuts.

## From a question to a reply

Open the exported file in an up-to-date browser with WebAssembly SIMD, workers and gzip decompression. Select **Text**, **Image** or **Token IDs**, enter a question and press **Write**. The input strip shows the actual units supplied to the model. A separate source field accommodates a short passage or image. The examples supply prompts only.

* A green underline marks a new 16 × 16 drawing. An orange underline marks a copy of a source interval. Select a copied mark to highlight the range it came from.
* **Show text** attempts a separate, exact reading. A square marks an unknown or ambiguous picture. The original stays visible. The byte IDs are native content tokens that recover the same spelling. A tokenizer could combine several bytes into a longer token.
* Select an output glyph. **Continue from here** retains the entire decision that produced it. If the model copied a phrase in one decision, every mark in the phrase stays together. To intervene, enter one replacement character before continuing. An outline marks the retained prefix. Violet marks the edited decision.
* **Save PNG** keeps the cells and their individual sizes. Open the PNG in the Image tab to use it again. A PNG sheet carries no labels or generation boundaries. Use the event sequence below to preserve boundaries.
* **Stop** destroys the worker and discards the partial reply. Reloading starts with an empty optical cache.

## Work with a stream directly

In the developer console of the exported file, run the following.

```js
const writer = window.EquiSymbolWriter
const question = await writer.prepare("Translate into English.\n", "一座山。")
const reply = await writer.write(question, {maximum: 64})
console.log(reply.events, reply.stop, reply.ms)
const reading = await writer.read(reply)
console.log(reading.cells, reading.text)
```

The writer emits an event for a drawing, a copied interval, a structural action or a stop. Each event has a `cells` array. Each cell is a width, a height and a flat row-major RGBA byte array. A copied interval contains the original stream pixels, including an unfamiliar shape even if the press has no entry for it. The words assigned later cannot change those pixels. Inspect the two optical measurements of a single character or use a raw image instead.

```js
const [first] = await writer.prepare("水")
const observation = await writer.observe(first)
console.log(observation.detail.length, observation.coarse.length) // 128, 256
const unlabelled = {width: first.width, height: first.height, rgba: first.rgba}
const stream = await writer.prepare("Which mark?\n", unlabelled)
const asIDs = await writer.read({events: [{cells: [first]}]})
const fromIDs = await writer.prepare({tokens: asIDs.ids})
const edited = await writer.write(stream, {
  source: fromIDs,
  history: [{action: "ink", cells: [unlabelled]}],
  maximum: 32
})
```

A visual prefix enters the same decoder as a freely chosen reply. The call returns only the new continuation. For a historical sign without a character code, pass its RGBA bytes or choose a file in the Image tab. Pass `{pieces: [new Uint8Array([230]), new Uint8Array([176,180])]}` for external UTF-8 byte pieces, even if the boundary cuts through a character. Native token IDs must be content addresses. The browser accepts no control IDs from text.

## Limits

* This implementation fits 1,024 positions including the surrounding turn markers. A question uses four such markers, and adding a source costs two more. A request can contain up to 256 decisions including prior events. A generated suffix can supply up to 4,096 cells. The browser PNG frame supports up to 960 cells with each dimension at most 128 pixels per cell. Pass shorter strips for larger results.
* The automatic page adapter cuts high-contrast, single-column print into cells before applying the neural camera. Inspect those cuts. They can join or split letters. Keeping a whole mark avoids cutting it internally. Typed characters absent from the training press appear as framed hexadecimal digits. A picture of the character can convey information absent from that fallback.
* The model can request a book, but the file has no collection. A lookup event by itself provides no evidence. Stopping at a step or width limit also differs from a learned end. The model can stop and still be wrong.
* The browser uses the same parameter values and the training press. Its convolution, arithmetic and image operations can round differently. An early difference can change every later decision.
* The 4,107,678 writer parameters and 908,352 optical parameters count learned scalars. The WebAssembly instance reserves 48 MiB. The JavaScript heap, decompression, page and browser use additional memory.

## Rebuild

With the checked-out project, the terminal Guided weights in their original folder, a Python environment for training, Clang with WebAssembly support and either `wasm-ld` or a Rust installation with `rust-lld`, run

```sh
python -m radial.build_web_pen "$GUIDED_FIT_SHA256" path/to/new-directory
```

Use the SHA-256 of the published Guided **fit receipt**. The exporter verifies the separate weights digest inside the receipt. It writes `writer.html` and `browser.json`. The latter binds the file, code, weights, compressed document contents and layout. The [tests](../tests/test_ilm_web_student.py) exercise all five decisions and browser operations on a development fixture. They use the actual optical model and an initialized writer and supply no language score.
