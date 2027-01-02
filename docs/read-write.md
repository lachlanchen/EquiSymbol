# Ask about a page and keep the original ink

[Browser reader for smaller computers](https://lachlan.lazying.art/EquiSymbol/read-page.html) · [Reading study](../evidence/stream-v1/answer-runs/) · [How translation works](../evidence/stream-v1/phrase-ink/)

**On the training workstation** open **EquiSymbol Read and Write** or run `ilm-read-write`. A local browser tab opens after loading the 4B body. The terminal prints the address. Keep the terminal open while you work and press Ctrl+C there to release the GPU. The trained reading and translation updates use the same body. Switching between them does not start another model server. The command needs the project's first GPU to be free. The previous edition remains available as `ilm-read-write-original`. Use [the CPU reader](read.md) during training.

The workstation has the original model, projected vocabulary and both local updates. These instructions assume that installation. Cloning the source alone does not install those assets. The [fit](../evidence/stream-v1/answer-runs/fit.json), [translation](../evidence/stream-v1/phrase-ink/fit.json) and [camera](../evidence/stream-v1/coherent-reading/browser.json) records identify the versions. No cloud account or remote inference is required.

## Read a notice

Choose **Find an answer**. Type a short passage, drop in a picture of horizontal print, or open a saved reading. No image is required. Supply the question in the same way. The two inputs may use different languages.

Try **Reading group**. Ask `读书会每周二在哪里见面？` about the English picture. In the [recorded run](../evidence/stream-v1/answer-runs/examples/desktop-cross.png) the answer was **Green Street Library**. Try `Where does the group meet on Friday?` on the same passage. It returned **City Museum**. Changing Tuesday to Thursday led the writer to [decline the Tuesday question](../evidence/stream-v1/answer-runs/examples/desktop-changed.png).

Look at the source strip. The first layer keeps the cropped letters. The next shows the camera's proposed reading. The writer can quote from this second layer. A perfectly matched quotation can still answer the wrong question. If the page repeats a phrase, step through its occurrences. The downloadable source strip is always the first match. An empty reply means the writer stopped at the first decision. It can miss an answer that is present.

Choose **Ask about this passage again** to change the question without reading the page a second time. Use **Save citation** for the original crop and its proposed reading. Save the answer to keep the newly written marks. Either paired file can become another input. In translation mode, the same passage can produce a Chinese draft. Inspect names, numbers and any warnings. Translations can omit information or invent a detail.

## Check a quotation on the original picture

Save the [two-column programme](../evidence/stream-v1/pictured-reading/examples/columns.png). Choose **Find an answer**, open the picture and set **Picture layout** to **Detect two columns**. Ask `Where does the afternoon tour start?` The camera looks for a gutter shared by several lines. When it finds one, it reads each region in order. The numbers mark the order it used. For ordinary paragraphs leave **Read across rows** selected.

[![The place of the quotation in the two-column example](../evidence/stream-v1/pictured-reading/examples/desktop-columns-map.png)](../evidence/stream-v1/pictured-reading/examples/desktop-columns.png)

In this example the writer returned **north gate**. Select the arrows beside the picture if more than one passage matches. The arrows move the highlight. **Save citation** always saves the first location, including when a different occurrence is highlighted.

Use **Save marked image** for a picture to share. The preview can be smaller than the input. It does not contain a reusable reading. Use **Save citation** for a two-layer stream. A citation keeps the pixels under each quoted glyph. It excludes the rest of the page. If the app cannot verify the original positions, it offers the strip without a page highlight. Check both the marks and their context before relying on them.

The **Include more Chinese forms** option is on by default for the page writer. It extends its inventory only when the camera sees a mark outside the original set. Set **Page alphabet** to **Original** to compare the same page. These settings apply to the page writer. The translator and small reader retain their own output choices.

[Phone view](../evidence/stream-v1/pictured-reading/examples/phone-columns.png) · [Download answer](../evidence/stream-v1/pictured-reading/examples/desktop-columns.eqr) · [Two matching phrases](../evidence/stream-v1/pictured-reading/examples/desktop-repeated.png) · [Measured replay](../evidence/stream-v1/pictured-reading/)

## Run once from a terminal

Each output directory must be new. The following example uses a notice created for this demonstration.

```bash
ilm-read-write \
  --text 'The Thursday session will be in Room 418. Participants for Friday should meet in Room 607.' \
  --question 'Where should I meet on Friday?' --out first

ilm-read-write --file first/answer/reading.eqr --mode read --out reopened
```

The [first process](../evidence/stream-v1/answer-runs/cli/first.json) returned **Room 607** in cells 81 through 88. The [second](../evidence/stream-v1/answer-runs/cli/second.json) recovered all eight marks. Try [the answer file](../evidence/stream-v1/answer-runs/cli/answer.eqr) directly or compare the [original quotation](../evidence/stream-v1/answer-runs/cli/citation.png).

To try the pictured example from the EquiSymbol repository root, run

```bash
ilm-read-write --file evidence/stream-v1/pictured-reading/examples/columns.png \
  --layout columns --question 'Where does the afternoon tour start?' --out tour
ilm-read-write --file tour/answer/reading.eqr --mode read --out review
```

The [first process](../evidence/stream-v1/pictured-reading/cli/first.json) records the physical locations in `trace.picture.cuts`. Boxes give left, top, right and bottom in the upright image, excluding right and bottom. An added separator has a null box. [Reopening the reply](../evidence/stream-v1/pictured-reading/cli/second.json) recovers the saved glyphs. A standalone strip does not retain page coordinates. Keep the original page and trace to reconstruct the overlay.

Replace the text argument with `--file page.png` for a screenshot. A question can use `--question-file question.png`. The two file inputs also accept UTF-8 plain text, reader IDs as a JSON array, a single EQG glyph layer, or an EQR pair. Reader IDs use the camera's table. Passing token numbers from an unrelated tokenizer can change the text.

A complete answer has an `answer/` folder. A quotation has a separate `citation/` folder. Each includes original and proposed glyphs as EQG files, PNG strips where they fit, and `reading.eqr` with the layers bound together. Open `trace.json` to inspect each written run, the highest scoring unconstrained choice, the number of legal choices and the surviving locations. Offsets count cells, start at zero and exclude the end. These probabilities describe local choices under a constraint. They do not measure answer correctness.

A one-shot command returns 0 for both an answer and a deliberate refusal. Read `trace.status` in standard output or `status` in `trace.json`. A [declined question](../evidence/stream-v1/pictured-reading/cli/declined.json) has status `declined`, no answer folder and an empty text field. An unfinished reply returns 3. An invalid file or unavailable model returns 2. [Check the saved outcomes](../evidence/stream-v1/pictured-reading/cli/replay.json). A damaged stream is rejected. Keep the output directory private if the page contains personal material.

## Limits

The [second Chinese training pass](../evidence/stream-v1/authentic-questions/) found four more exact answers but lost 28 correct refusals on separate groups of 128 questions each. The application keeps the first reading update. Verification of the current interface covers [100 previously measured requests](../evidence/stream-v1/pictured-reading/).

On a repeated Chinese web reading test it returned only 28 of 128 answerable cases exactly. It missed many valid answers even with the wording on the page. Check the original, especially when spelling, hours or numbers matter.

The page and question share a 1,536-position context including instructions and a reserve of 128 writing steps. The quoted answer stops at 128 visible marks at most. Oversize requests are rejected. The small span selector is independently available with `--reader small` when a question is supplied. It attempts an answer even with weak evidence. Its combined input limit is 960 marks.

The optical model was developed on horizontal English and Chinese print. Scans with many columns, tables, handwriting, rare names and unfamiliar typefaces can make it misread an otherwise simple question. A mark with no writing address stays in the paired stream. A quotation cannot cross it. This model is designed for short answers grounded in the supplied passage. It has no live web or database access.
