# A picture in the middle of a sentence

[Open the unified glyph reader](../reading-layer/use.md) for automatic cuts, 384-value observations, visual interventions, passage selection and generation with a separate ink download.

Select a glyph, replace it with a drawing and pass the edited stream back to the model. A drawing can have transparent pixels, colour and arbitrary dimensions. It needs no entry in a character table.

[![The eighth position in a sentence, replaced by an unencoded drawing](intervention.png)](browser.json)

[Inspect or edit one visual activation](reading-room/) · [Reading rubbings, clay tablets and vertical pages](camera.md) · [Illustrated word origins](../illustrated/README.md)

[Ask about an unnamed sign on a vertical page](../ancient/manuscripts/context/reuse/). The page reader returns the original crop, accepts another drawing as the next question and lets you intervene on the visual output weights.

## Try the local workspace

The [application](../../../radial/stream_desk.py) listens on the loopback interface. It uses the [local model manifest](model.json) and requires the corresponding private assets. A source checkout alone does not include the language checkpoint, scanned books or the full local index.

```sh
python -m radial.stream_desk
```

On a machine with the matched fonts, add `--outlines` for [visible historical characters and ambiguous readings](../impressions/README.md). The browser exports the original ink and can project uniquely identified characters back to words. Turn off this projection to keep all enlarged outlines as images.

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

## Inspect an unmarked paragraph

```sh
python -m radial.stream_desk --inline 470af44983816d600a659a89a8e8465982007829a02245a861e5d285f643a86f
```

Select **Generation settings → Page reader → Automatic** and open a scan. The attached [reader](../../../radial/stream_sight.py) automatically groups drawings and interleaves them with its best reading of the surrounding print. The original cuts and the proposed mixed sequence have separate downloads. **Use pictures only** returns the sequence of unencoded cells in mixed-stream order. Selections retain their colours, alpha and dimensions even when the panel shows a thumbnail. A photograph with no detected pictures keeps its first reading. **Print + pictures** requests the proposed text interpretation even on such a page. Ordinary raw capture is still the default. This filter [misses small drawings and can split a single sign](../inline/contrast/README.md).

An [actual browser check](inline.json) uses the first standard page of the new six-book evaluation. The unprojected file has 1,004 cells and the mixed file has 1,000. A [pixel replay](../../../research/check_stream_sight.py) mapped each of the ten returned pictures to its exact original rectangle. The order of the mixed positions and the exported pictures agrees. The geometric detector put a crop across two lines in third position. Alignment to the recognized text placed it ninth. The page contained four real drawings. Preservation of pixels establishes neither complete detection nor the correct reading order.

When fitted visual word attachments are available, **Mixed writing** exposes the actual image gate and the per-occurrence mass at every output step. Repeated pictures share an output word. Select a position to adjust its relative log weight at one step and rerun the decoder. A change is recorded in the output trace. Larger image scores within the branch cannot force the model to choose a picture when it prefers a lexical answer. The two [integration fixtures](../../../tests/test_stream_sight.py) use controlled scores.

## Preserve doubtful readings and compare the neighbouring text

```sh
python -m radial.stream_desk --outlines --keep-ink --context bd81b55a3a6dfe5eae12494470c3065a601c365a0973672a6e265c4de53433ad
```

The [confidence rule](../heritage/selective/README.md) can leave a low-scoring isolated sign as a drawing. Under **Generation settings** the original proposal remains available. Its score is a classifier output and can be wrong. **Context reader** takes a stream or image frame with one uncoded sign between known characters. The [fixed model](../contextual/README.md) displays a reading separately. Open the output details for the visual, prefix and suffix scores. The output download still contains the original sign.

Try the [visually identical letters](../impressions/ranks/README.md) to compare **Use saved spelling** with optical recognition. A PNG preserves the framed image. An `.eqg` preserves the stream in its own vocabulary. An `.eqh` can also supply choices for ambiguous letters. [Actual browser downloads](reading.json) were [read back independently](../../../research/check_stream_desk_reading.py) in Python.

## Browse an EPUB

Open a local EPUB up to 13.5 MB or drag it into the input area. The [book importer](../inline/source/README.md) opens the first illustrated passage. Search by word, move to the next match or include text-only passages. The model receives only the current selection. Inline pictures retain their original resolution in the downloadable stream. CSS and alternative text are excluded.
