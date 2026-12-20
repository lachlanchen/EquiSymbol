# Read a question and answer in words and pictures

[Visual desk](../visual-dialogue/interface.md) · [How an illustrated page is found](../visual-library/interface.md) · [How the writer learns](method.md)

The **Mix type and pictures** control is an experimental option in the local visual desk. It requires the private shelf and matching local releases of the title reader and a mixed writer. Select a trained law explicitly. An unavailable release raises an error.

```sh
python -m equisymbol.visual_dialogue.web --device 0 --model untouched \
  --library adapted --inline split
```

Open [the example question about 牛](http://127.0.0.1:8193/?lang=zh&sample=interleave) on the workstation running that command. The example fills the question box and selects mixed output. 牛 is a familiar entry. Change the writing system, the order, the word or the language. An image, an EQG stream or a token list can also supply the question. Select **Look up in books**.

1. The title reader sees a picture and writes a headword. The local shelf opens this entry if it can. The full numbered page is visible under the answer.
2. The writer sees the page and question. It writes a stream of ordinary glyphs and original pieces. A number under an original is the row address. **Written by the model** identifies the other parts, even when they happen to match some wording on the page. The writer may select a different entry, miss a drawing, write something unsupported or stop early.
3. **Use reply as page** sends the returned glyphs straight into the next reading session. It works without a Unicode name for each drawing. **Use as source page** sends the whole reference page instead. Either choice clears the previous conversation. Choose **Write reply** to ask about the new source.

The equivalent file interface is

```sh
python -m equisymbol.visual_dialogue.reference \
  'For 牛, show the original oracle bone form, type its Mandarin reading, then show the original seal form.' \
  --device 0 --arm adapted --inline split --out local-answer
```

Use a new output folder. Choose `--inline flat` to use the other law, or omit `--inline` for quotation alone. You can specify `--inline-expected` with the SHA-256 of the mixed weights. For additional characters the [larger private edition](../visual-library/characters.md) is available separately.

Keep the complete record to inspect the path. The raw EQG file contains the strokes before adjacent word pieces are reassembled. The answer EQG file preserves the resulting glyphs. The JSON ledger carries channel boundaries, feedback addresses, stop status and source labels. The standalone answer PNG is a preview. Displaying a picture or putting it back through the model preserves the image without necessarily preserving a reading, a provenance label or the distinction between a typed and a quoted digit.
