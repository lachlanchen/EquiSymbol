# Ask about a page and keep the original ink

[Browser reader for smaller computers](https://lachlan.lazying.art/EquiSymbol/read-page.html) · [Reading study](../evidence/stream-v1/answer-runs/) · [How translation works](../evidence/stream-v1/phrase-ink/)

**On the training workstation** open **EquiSymbol Read and Write** or run `ilm-read-write`. A local browser tab opens after loading the 4B body. The terminal prints the address. Keep the terminal open while you work and press Ctrl+C there to release the GPU. The trained reading and translation updates use the same body. Switching between them does not start another model server. The command needs the project's first GPU to be free. Use [the CPU reader](read.md) during training.

The workstation has the original model, projected vocabulary and both local updates. These instructions assume that installation. Cloning the source alone does not install those assets. The [fit](../evidence/stream-v1/answer-runs/fit.json), [translation](../evidence/stream-v1/phrase-ink/fit.json) and [camera](../evidence/stream-v1/coherent-reading/browser.json) records identify the versions. No cloud account or remote inference is required.

## Read a notice

Choose **Find an answer**. Type a short passage, drop in a picture of horizontal print, or open a saved reading. No image is required. Supply the question in the same way. The two inputs may use different languages.

Try **Reading group**. Ask `读书会每周二在哪里见面？` about the English picture. In the [recorded run](../evidence/stream-v1/answer-runs/examples/desktop-cross.png) the answer was **Green Street Library**. Try `Where does the group meet on Friday?` on the same passage. It returned **City Museum**. Changing Tuesday to Thursday led the writer to [decline the Tuesday question](../evidence/stream-v1/answer-runs/examples/desktop-changed.png).

Look at the source strip. The first layer keeps the cropped letters. The next shows the camera's proposed reading. The writer can quote from this second layer. A perfectly matched quotation can still answer the wrong question. If the page repeats a phrase, step through its occurrences. The downloadable source strip is always the first match. An empty reply means the writer stopped at the first decision. It can miss an answer that is present.

Choose **Ask about this passage again** to change the question without reading the page a second time. Use **Save citation** for the original crop and its proposed reading. Save the answer to keep the newly written marks. Either paired file can become another input. In translation mode, the same passage can produce a Chinese draft. Inspect names, numbers and any warnings. Translations can omit information or invent a detail.

## Run once from a terminal

Each output directory must be new. The following example uses a notice created for this demonstration.

```bash
ilm-read-write \
  --text 'The Thursday session will be in Room 418. Participants for Friday should meet in Room 607.' \
  --question 'Where should I meet on Friday?' --out first

ilm-read-write --file first/answer/reading.eqr --mode read --out reopened
```

The [first process](../evidence/stream-v1/answer-runs/cli/first.json) returned **Room 607** in cells 81 through 88. The [second](../evidence/stream-v1/answer-runs/cli/second.json) recovered all eight marks. Try [the answer file](../evidence/stream-v1/answer-runs/cli/answer.eqr) directly or compare the [original quotation](../evidence/stream-v1/answer-runs/cli/citation.png).

Replace the text argument with `--file page.png` for a screenshot. A question can use `--question-file question.png`. The two file inputs also accept UTF-8 plain text, reader IDs as a JSON array, a single EQG glyph layer, or an EQR pair. Reader IDs use the camera's table. Passing token numbers from an unrelated tokenizer can change the text.

A complete answer has an `answer/` folder. A quotation has a separate `citation/` folder. Each includes original and proposed glyphs as EQG files, PNG strips where they fit, and `reading.eqr` with the layers bound together. Open `trace.json` to inspect each written run, the highest scoring unconstrained choice, the number of legal choices and the surviving locations. Offsets count cells, start at zero and exclude the end. These probabilities describe local choices under a constraint. They do not measure answer correctness.

A one-shot command returns 0 on completion, 3 on a refusal or incomplete answer, and 2 for an invalid input or unavailable model. Check the trace for the distinction. A damaged stream is rejected. Keep the output directory private if the page contains personal material.

## Limits

On a repeated Chinese web reading test it returned only 28 of 128 answerable cases exactly. It missed many valid answers even with the wording on the page. Check the original, especially when spelling, hours or numbers matter.

The page and question share a 1,536-position context including instructions and a reserve of 128 writing steps. The quoted answer stops at 128 visible marks at most. Oversize requests are rejected. The small span selector is independently available with `--reader small` when a question is supplied. It attempts an answer even with weak evidence. Its combined input limit is 960 marks.

The optical model was developed on horizontal English and Chinese print. Scans with many columns, tables, handwriting, rare names and unfamiliar typefaces can make it misread an otherwise simple question. A mark with no writing address stays in the paired stream. A quotation cannot cross it. This model is designed for short answers grounded in the supplied passage. It has no live web or database access.
