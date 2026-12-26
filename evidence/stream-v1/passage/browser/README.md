# A reading session with one model

The [browser reader](../../../../docs/read-together.md) ran on one RTX 4090 D. Six requests used one resident Qwen3-VL-8B-Instruct backbone. Every output closed on its own. Each saved EQG yielded the same glyphs as the image on the screen. These [preselected examples](../browser-plan.md) test the interface. They repeat earlier cases and cannot estimate accuracy.

| Input | Visible answer | What the check found |
|---|---|---|
| [Pasted paragraph](paste.png) and question about the first day | [西门](first/answer.png) | The text says 东门. The answer is wrong. |
| [Same paragraph, question about the next day](both.png) | [西门](second/answer.png) | The two desks exchanged places. This answer is right. |
| [Second question from a saved glyph stream](../second/source/question/glyphs.eqg) | [西门](glyphs/answer.png) | Same sheet, model view, decision stream and answer bytes. |
| [Reply as a new source](translated.png) | [West Gate](readback/answer.png) | The model translated the two visible characters. |
| [Time question with no file](bus.png) | [20:40](bus/answer.png) | A typed question goes through the same reader. |
| [A page with two tables](table.png) | [77](table/answer.png) | Number in the Action row under Chinese. |

[View the narrow layout](narrow.png) · [Inspect all hashes and measured times](result.json) · [Run the check](../../../../research/passage/browser.py)

The first run placed file controls too close together. The second uses the same six requests, lets the controls wrap as a group and checks their labels in both layouts. Both runs returned identical answer images and glyph packets. No answer was supplied to the model. The last image is [page 69 of an earlier edition of the project paper](https://github.com/lachlanchen/EquiSymbol/blob/6b863944044e051bb1c68c1aa9e4d7f9e6745113/paper/glyph-stream/nature.pdf#page=69).
