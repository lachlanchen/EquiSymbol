# Can a browser return the original ink?

[Open the experimental page](https://lachlan.lazying.art/EquiSymbol/address.html?lang=en&key=pixels) · [中文](https://lachlan.lazying.art/EquiSymbol/address.html?lang=zh&key=pixels) · [Reader and CLI](../../../../../../models/glyph-stream/address/) · [Study design](plan.md) · [Evaluation of the learned models](../)

The browser reproduced both decisions on every comparison with the CPU model. It also reproduced a limitation of the reader. A new layout with longer year labels defeats both its line detector and its learned date selection.

## The embedded example

The page contains a two-column [reading list](../../../../../../radial/build_address.py) that can be shared with the reader. Each example pairs a subject with the year in which the cited preprint first appeared. This authored example was used for debugging. It provides no independent test of generalization.

[![The unassisted browser trial with the query prediction](spacing.png)](https://lachlan.lazying.art/EquiSymbol/address.html?lang=en&key=prediction)

The original camera split this page into seven rows and fourteen pictures. It declined both fields for every query. A [spacing adjustment](../../spacing/) found 49 rows and 2,013 pictures. Two subject labels passed the overlap test. Both corresponding dates missed it. The two interfaces display the selected pieces unchanged. A large probability assigned to absence can accompany an incorrect refusal. Compare the [original screen](original.png), the [phone layout](mobile.png) and the [complete replies](example.json).

| Subjects in print order | Heading address | Year address | Area overlap, heading / year |
|---|---|---|---|
| attention, context, distillation, language, masking | declined | declined | 0 / 0 |
| pixels | 792 + 6 | 799 + 3 | 0.841 / 0.387 |
| planning, prediction | declined | declined | 0 / 0 |
| retrieval | 1,350 + 9 | 1,360 + 3 | 0.645 / 0.387 |
| translation, video, vision | declined | declined | 0 / 0 |
| entropy (absent) | declined | declined | — |

The addresses give a zero-based offset followed by the number of cells. Neither version recovered a complete pair among the twelve present questions. Both rejected the absence probe. The earlier [book scores](../) concern a different print layout, shorter date tags and a camera developed on that edition.

## Working with the stream

The HTML runs offline. Load a page of up to five megapixels or a saved stream. A query can supply up to 24 pictures. The following example uses the console on the open page. The page is processed once and the query can change.

```js
const engine = await AddressBook.open()
const input = await engine.file(engine.page())
const field = engine.install(input.cells)
const tokens = engine.encode("pixels")
const response = field.ask(engine.tokens(tokens))
for (const part of [response.first, response.second]) {
  if (part.packet) {
    const cells = engine.read(part.packet, input.cells)
    console.log(part.position, await engine.fingerprint(cells))
  }
}
```

Convert a typed string with `engine.keys`. Read an uploaded image with `await engine.file(file, "key")` and supply its `.cells`. Each cell carries width, height and RGBA bytes. Use `engine.frame(cells)` for a lossless PNG or `engine.sheet(cells)` for an HTML stream. Keep the original cells with the address. An address alone cannot reproduce the image. Installing a different page invalidates the previous field. The query checks in [Chromium](../../../../../../research/check_ilm_address_show.py) cover a typed key, three token formats, PNG and HTML. These six paths returned identical key pixels and decisions for the same key. This verifies routing on one example.

## A separate test on real pages

For the registered port we used the original camera, Predict weights, two fonts, questions for present and absent entries, and a blank-key control. The same 65 pages and 4,584 cases went through two input paths. One began with the saved measurements. The other regenerated them from the actual pages. All 347,945 measured cells matched. The second path could reuse the numerical computation after exact feature equality. This is one set of decisions.

* All 9,168 locations or refusals matched PyTorch. Of these decisions, 7,821 were refusals and all 1,347 returned fields matched the original pixels. The result includes the blank controls.
* Selected probabilities changed in 3,364 cases, by at most 0.00006915. Absence probabilities changed in 3,928, by at most 0.00002420. No discrepancy reached 0.0001. [Full counts and times](numerical.json) and [individual page records](pages.jsonl.gz) include the numerical differences.
* The serial WebAssembly run measured 92.44 ms per two-output query in Node, plus 39.48 s to locate lines and 8.95 s to extract features across all 65 pages. The [Python CLI check](cli.json) used the first positive and negative query of the first page of each split. All four matched, with 34.1–38.6 ms for repeated questions after page processing and 2.15–2.62 s for a fresh process.
* The self-contained HTML occupies 1,318,680 bytes, including 659,224 bytes of float weights and 20,973 bytes of WebAssembly before text encoding. The two weight arrays cover 34,276 camera and 130,530 reader parameters. No server inference is required.

Run `python -m radial.build_address` from the repository root. To reproduce the first version use `python -m radial.build_address --original --output original.html`. The [browser receipt](example.json) includes both page hashes. The [numerical check](../../../../../../research/check_ilm_portable_address.py) and [CLI check](../../../../../../research/check_book_point_cli.py) require the licensed source edition and private records. No book photographs are embedded in this release.
