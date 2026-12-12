# A picture in the middle of a sentence

Select a glyph, replace it with a drawing and pass the edited stream back to the model. A drawing can have transparent pixels, colour and arbitrary dimensions. It needs no entry in a character table.

[![The eighth position in a sentence, replaced by an unencoded drawing](intervention.png)](browser.json)

## Try the local workspace

The [application](../../../radial/stream_desk.py) listens on the loopback interface. It uses the [local model manifest](model.json) and requires the corresponding private assets. A source checkout alone does not include the language checkpoint, scanned books or the full local index.

```sh
python -m radial.stream_desk
```

Open [the workspace](http://127.0.0.1:8180/) on the host running the server. Type a line and select **Read**. You can also drop a photo or paste a screenshot. **Pixels** previews the original cells at display scale. Click a cell to inspect it, save the full raster, change its position or replace it. **Use this stream** makes it the next input. Text-only replies copy as text. Mixed replies offer a PNG to the clipboard. Keep a file for exact recovery because clipboard software can change colours or alpha.

* **.eqg** stores the balanced address words and the original RGBA bytes once per distinct image. Reading the file requires the same symbol vocabulary. Text hypotheses and book labels stay outside it.
* **PNG** saves the original rectangles in an image with visible edge rulers. The model recovers the cell boundaries without a caption file. An answer with very unequal image sizes may produce several pages. Use the single .eqg file to move a long answer.
* **Download record** saves the generation trace, including whether a stop was reached. It can contain the entered material. Keep private records local.

In the chart reader, drop a full page from a supported [character history book](../book-plates/transfer.md) and ask for a form. A photo of the question also works. To test the visual binding, edit one picture without changing the cell count. **Rebind pictures** keeps the photographed captions and asks the same trained reader to select from the edited bank. The receipt marks replaced pictures and removes their page coordinates. Use **Use this stream** for an independent sequence with the captions removed. The [standalone chart reader](../whole/illustrator.md) also works without the language backbone.

The **Sources** tab opens entries by exact headword in the training collection. A dictionary entry and a language-model reply have different origins. **Training** plots [actual logged validation scores](training.png). The checkpoint used in this [replay](../../../research/check_stream_desk.py) is a fixed continuation model at step 57,344. The private `--local-plates` option enables two local scans. The optional `--partner cuda` loads Qwen3-VL separately.

## What the browser returned

The [browser check](browser.json) inserted a new 81 × 77 drawing, duplicated it, moved it, deleted one instance and restored it. The resulting input held the identical picture at positions seven and nine, both encoded at local address 16,384. A fresh read recovered its original 24,948 RGBA bytes at both positions, including RGB values under transparent pixels.

On a seven-form chart the question “小篆长什么样？” selected position three. After replacing that position with the drawing, the model produced the same address field and returned the new picture. A browser download, an .eqg round trip, a PNG round trip and the **Use as input** action all preserved it. The clipboard test captured the PNG supplied to the browser without writing to the operating system clipboard. The editor also fit a 390-pixel viewport. This one chart is an interface check. The [separate question experiment](../whole/README.md) measures selection accuracy.

A limitation is visible in the [32-step continuation](bytes.json). Its text branch emitted the Unicode object marker three times. None of those positions selected the drawing. The last action left the opening byte of an unfinished UTF-8 character, retained as an image of a byte fragment. The absence of a complete UTF-8 string accounts for the empty text field in the receipt. An actual visual reply needs a chosen image address as well as lossless transport.
