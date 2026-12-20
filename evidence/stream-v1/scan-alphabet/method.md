# The drawing and its label take separate paths

[Decision rules](protocol.md) · [Pages](sources.json) · [Reference review](review.json) · [Scan interface](../../../equisymbol/scan_alphabet.py) · [Earlier compact decoder](../whole/)

A reader may need several historical forms that share a modern spelling. The spelling cannot identify which one to copy. A different problem arises when the writer understands the question but cannot print the answer. For a quotation the original rectangle already supplies the spelling surface.

The camera first tests the orientation of the whole page, detects the forms and groups a column. The same gate, detector, grouping and source rectangles serve all readers. For the new writer the temporary alphabet has one to nine different visible marks. Keep each at its original resolution. The [cutting algorithm](../../../radial/stream_imprint.py) finds the ruling lines and separates the letters of a vertical label. Place the letters in reading order on one line. Do not identify characters in this operation. When a cut fails use the uncut strip if available, otherwise leave white space. Distinct experiments supply the uncut vertical print or the old optical reading printed as Chinese, with blank space on abstention. For the two diagnostic changes, move the first label to the end or move the first whole row to the end. Issue fresh row numbers. No linguistic rule identifies which script was requested.

Use a 760-pixel-wide view with a 68-pixel heading and 144 pixels per row. Only the preview can change size. For every answer compare the returned physical glyphs in order, at the full output resolution, against crops of the original upright scan. Recover the output addresses from these glyphs, including repetitions. Turn each question into the same anonymous sequence of native 32-pixel tiles for both readers. The [tile palette](../../../models/glyph-stream/tiles/manifest.json) covers every question character. The large reader sees the resulting printed image. Process the six named requests about one page together and the two mixed requests together. Keep the page reader, Split update, original greedy decisions and stop ceilings fixed.

Use the earlier 55,262-parameter ink question network with the original weights and [maximum complete answer mass](../../../radial/stream_answers.py), including the alias for asking for the entire column. Supply its trained caption features from the same original boxes. Keep unanswered searches as failures. It has no mixed output in this comparison. Report its separate cost including the detector and caption network.

Select geometry matches by maximizing the sum of eligible overlaps, with no match below 0.5. For a question with two or three requested drawings keep all those present in the printed sequence. The distinction between an absent stage and an undetected stage is determined only from the independent review. References include the actual second-row exceptions and skip a printed notice that a stage was missing or the same as another. One of the 448 proposed rectangles included a horizontal rule. The review narrowed it to the printed drawing. Do not read the private review key until every arm has emitted and all outputs are closed.

## Local input

With the original local plate weights installed, a photograph alone is enough to inspect the automatic cuts.

```sh
python -m equisymbol.scan_alphabet leaf.png --out cuts
```

After the page and mixed writers are installed, the same input can be queried. The command takes a fresh output directory. It does not open a character index or retrieve any catalogue answers.

```sh
python -m equisymbol.scan_alphabet leaf.png --device 0 \
  --question '请依次给我看小篆和甲骨文。' --out two-drawings
python -m equisymbol.scan_alphabet leaf.png --device 0 --mixed \
  --image question.png --out reply
```

The request may also be a glyph stream (`--glyphs`) or token file (`--tokens`). The upright source, cuts, automatically numbered view, actual question and returned sequence remain in the output directory. The preview is for reading. Each file in `quoted/` holds the original pixels. The entire `answer.eqg` can become the input to another visual question. A rejected scan produces a status and no answer. This camera is specific to the illustrated column layout.
