# Take a drawing from an uploaded page

Start the [local reader](../visual-dialogue/combined.md) with the book weights installed.

```sh
python -m equisymbol.visual_reader --device 0 --books
```

Open the printed local URL. Add `?lang=zh` for Chinese. Load a page with one column of illustrations and vertical captions, for example a table of historical character forms in 汉字演变五百例. Ask for two forms in a particular order. Choose **Quote a drawing** (从原页摘图). The model proposes the forms, cuts their printed captions into letters and makes a numbered page. No transcription or heading is needed. The numbered page is visible under the reply.

Hover over a drawing or focus it with the keyboard to find its original position. The position refers to the displayed source image before the table is turned upright. Download the reply as a sequence of glyphs with **EQG**, or choose **Use reply as page** to ask about those marks directly. For an answer that can include words, turn on **Mix type and pictures** before requesting the drawing. The small type beneath an image gives its address. A typed passage carries a separate label.

**Download record** saves the actual upright page, numbered view, original crops, caption pictures, question, generated glyphs, actions, weights and image hashes. The image data stay on the local machine. A new scan never consults the character index. The ordinary **Look up in books** command still uses the local collection. **Write reply** answers a general question about the displayed page.

## Limits and check

This camera was fitted to illustrated Chinese dictionaries with up to nine forms in a column. It can miss forms, join strokes or select the wrong row. The same modern character may have several drawings. Check the actual pixels. The interface uses the selected book and mixed writers in the [combined edition](../visual-dialogue/combined.md). The [six-view comparison](method.md) always uses Split for the mixed output. A different selected writer and single-question decoding can change an answer.

After the six-view scores and combined reader are sealed, check page ordinals 0, 1, 32 and 33, without replacement. Upload the full PNG in Chromium. Send a two-form question and a mixed request as native glyphs on each, alternating Chinese and English by ordinal. Verify the original picture behind each returned mark, downloads, and reuse of nonempty replies. Compare the exact outputs to the corresponding batched horizontal responses, including stops. Report differences separately. This is an interface replay. It does not replace the registered score. Keep original pages, downloads and screenshots private.
