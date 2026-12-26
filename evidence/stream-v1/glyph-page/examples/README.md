# Reading a page after the image has gone

[Run the local reader](../../../../docs/glyph-page.md) · [Questions fixed before the test](../browser-protocol.md) · [All 14 readings](result.json) · [File hashes](verification.json)

![The saved page, the question in glyphs and the returned number](glyphs/screen.png)

The [printed article](../../sightline/article.png) contains two tables, surrounded by prose. A learned detector found 459 groups of marks. The remaining ink went into 392 small pictures. The [saved stream](article.json) needs 578,702 bytes before the browser's base64 wrapping. It consists of one EQG packet and a map of positions. The browser reopened the stream after clearing the source. No web page, PDF text or separate original scan was supplied to the model for that reading.

**In the upper table, in the row Action, what is the number under Chinese?** With the original [photograph](photo/screen.png) the answer was [77](photo/answer.png). After opening the saved stream the reader wrote exactly the same two marks, byte for byte, with the question as [text](text/result.json), [tokens](tokens/in.json), [glyphs](glyphs/in.eqg) or a [new picture](image/in.png). [Download the answer](glyphs/answer.eqg).

| Which marks did the model see? | Answer | What happened |
|---|---:|---|
| [All](glyphs/screen.png) | 77 | Correct |
| [Inside the detected boxes](words/screen.png) | 77 | Correct |
| [Outside the boxes](remainder/screen.png) | 1000000000 | Wrong |
| [Box contents in a new sequence](strip/screen.png) | 5756 | Wrong |

All four answers ended naturally. Reflow changes the scale and surroundings as well as the positions. The correct answer can disappear when the layout changes. This single page does not establish how often that happens.

The reader also found [20,480](amount/answer.png) prepared requests and a time of [63.4 ms](cost/answer.png) in the lower table. On a separate notice it answered 周六要进馆还书，应该走哪个门？ with [东门](east/screen.png). After the notices exchanged the doors' roles the same question elicited [西门](west/screen.png). Both responses match the text. The saved notices are [east](door-east.json) and [west](door-west.json). The automatic layout model added blank rows to each. Removing the added rows reproduced the original [first](../../reading-table/q00/notice.png) and [second](../../reading-table/q04/notice.png) images exactly.

## Two questions without a source attachment

For “Translate into Chinese: The meeting has moved from Monday to Thursday at 3 pm.” the ordinary reader wrote [会议已从周一调整至周四下午3点。](meeting/screen.png)

![The model returned two forms of 馬 in the requested order](horse/screen.png)

The Page writer selected [two drawings](horse/answer.eqg) from the public atlas for 馬, first the bronze inscription and then the oracle-bone form. Their packet is identical to the [previously attributed pair](../../page-alphabet/browser/horse2/answer.eqg). See the [atlas comparison](../../page-alphabet/browser/) for the source and an error on another character. The two pictures were selected from the atlas, with no new reconstruction of the strokes. This experimental update is local. The [portable reader](../install.json) continues to offer its standard illustration mode.

## Reproduction

The [browser check](../../../../research/glyph_page/browser.py) used a running local server, Ink for the supplied pages, Original for translation, and the local Page weights for the illustration. The first check assumed a single kind of spacing change and stopped when a second reversible kind was detected on the first notice. We corrected only that check and repeated the same 14 requests. All ten answers completed earlier had identical EQG bytes on repeat. The table and source material have been seen in earlier experiments. These are interface checks. The model can return a confident wrong number.
