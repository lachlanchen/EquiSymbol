# Ask several questions about one page

The reader can hold a page in memory while you ask independent questions. It reads the page image once. Each answer starts with that same page, with no access to earlier questions or replies. It saves the visible answers as editable glyphs, including the actual spelling decisions before the display step. This is useful when comparing dates, quantities or labels in one chart. An answer can be fluent and wrong. Check it against the original.

From the repository root with the [general reader](../shared-reader/) and its weights installed, replace `poster.png` with a local file.

```bash
python -m equisymbol.read_page --page poster.png \
  --text 'Where is the event?' --text 'What is the date?' \
  --out poster-reading
```

A picture is optional. Render a supplied passage and the questions themselves before passing them to the vision model.

```bash
python -m equisymbol.read_page \
  --passage 'The west gallery closes at six. The east gallery stays open until eight.' \
  --visual --text 'Which gallery stays open later?' --text 'When does the west gallery close?' \
  --out gallery-reading
```

The questions may also arrive through `--image`, `--glyphs` or `--tokens`. Repeat any of them for the next question. A token file is JSON containing a `vocabulary` of `native` or `qwen` and its integer `ids`. The reader converts it into visible writing and checks whether its spelling survives the conversion. It can see a photographed question even if it cannot transcribe it.

## Reading the evidence

* `answers.json` contains the actual replies and stop decisions, model settings, page identity, image grid and number of bytes in the shared attention tensors. The latter excludes model weights, pixels, ordinary program memory and temporary calculations.
* `source/material` holds the positioned glyphs, residual page and geometry, or a plain glyph stream for a typed passage. The layer keeps the original image even when the optical boundaries are poor. A long page can have multiple bands. The vision model sees a single reassembled page. These bands are storage boundaries and can cut through a word.
* Each numbered folder includes its own question, answer stream, PNG preview, decision stream and `reply.json`. Only one copy of the page is saved. Use a new output directory for another reading.

```bash
python -m equisymbol.read_page --page poster-reading/source \
  --glyphs poster-reading/0001/question/glyphs.eqg --out repeated-reading
```

Reopening a saved source checks the stored marks and image, and recomputes attention. After editing a layer, point the command at the edited `material` directory to start a new page. The saved tensor state never travels with a file. In Python, `open_sheet.open_page` holds the original snapshot only until its context closes.

## Scope

The default view has a budget of 2,560 image positions. Use `--view full1280` or `--view whole` to reduce this. The source can be a still JPEG, PNG or WebP up to 64 MiB, 64 million pixels and 16,384 pixels per side. Detailed print can become illegible when the page is reduced to the viewing grid.

The default short instruction allows 64 writing decisions when the question can be read back exactly. Otherwise the reader uses the pictured question and a longer answer instruction. `--long` uses that instruction throughout. `--visual` also shows the question as an image, even if it is typed. These two modes default to 192 steps and accept `--limit` from 1 to 512. A reply that reaches the cap can be incomplete. The [study protocol](protocol.md) defines a separate test of time, quality, and the effect of splitting the attention calculation.
