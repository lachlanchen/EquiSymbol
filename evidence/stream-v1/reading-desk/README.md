# A reading desk that keeps one copy of the page

[Install and use](usage.md) · [中文指南](usage.md#直接用中文提问) · [Examples and image credits](pages.md) · [Experiment](protocol.md) · [How the memory works](state.md) · [Lean proof](../../../research/formal/ReadingDesk.lean)

You can start with a question alone, put a picture on the desk, or open a reply from an earlier reading. Each answer is a stream of glyphs. Open it as a question or as a new source without translating the unfamiliar shapes into character codes.

**Ask** uses the general language model. A follow-up can refer to its previous answer. A fresh question about the same page uses only the page. You can switch back and forth, or change the source entirely. **Show area** estimates where an answer may be found. **Find forms** retrieves source drawings for a character from a local illustrated edition. **Quote a mark** copies a drawing directly out of the page. They are separate operations. A correct copy can still be the wrong passage.

The 8B visual and language backbone is [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b). EquiSymbol adds the reading state, glyph feedback, search and visual selection models. General writing uses a finite vocabulary. The two quotation tools can supply marks beyond that vocabulary.

## What happened in the browser

We installed the [selected files](../../../reading-desk-files.txt) in a separate directory and opened a local Chromium session. These are known, deliberately chosen demonstrations. The screens, returned drawings, masks, token list and downloadable packets are in [examples](examples/).

### Ask about a table, then refer to the answer

[![Two questions and a follow-up on a research page](examples/tables.png)](examples/tables.png)

Question | Actual reply | Earlier positions reused
---|---|---:
How many Chinese drawing requests did Convolution get right? | [53](examples/table-first.eqg) | 0
Which row gave that count? Answer in a short phrase. | [Convolution row](examples/table-follow.eqg) | 2,550
In the row Pictures first, what was the adapted cost in ms? | [63.4](examples/table-fresh.eqg) | 2,513

The last question had access to the original page alone. We also sent the first question as a [list of token IDs](examples/question.json) and as a [packet of glyphs](examples/question.eqg). Both produced the same visible question, decisions and reply as typing it. A reader answering “Convolution row” could have repeated the name from the question.

### Ask for the forms of a character

[![A question about water with no source uploaded](examples/water-forms.png)](examples/water-forms.png)

The typed request “Show the historical forms of 水 from earliest to latest.” returned an oracle bone, bronze and seal example. Download [the three marks](examples/water/answer.eqg) or [the new page made from them](examples/water-compare-page.png). The next [description](examples/water-observation.png) counts vertical lines unreliably. These are sourced examples of writing. See [credits for the individual plates](../local-illustrations/examples/readings.json).

A second request exposed a serious error. The [image](sun.png) reads “请从晚到早展示日字的历代字形。” The reader chose [到](examples/sun-forms.png) instead of 日. It recognised the strokes of 到 accurately. The selected location in the sentence was wrong. Its comparison of the [returned forms](examples/sun-observation.png) therefore describes a different entry. An exact optical match is insufficient evidence that the question was understood.

### Choose a mark by what happened

[![The first Chinese dispatch record and the selected glyphs](examples/parcel-zh-0.png)](examples/parcel-zh-0.png)

We wrote a [dispatch record](pages.md) with four pictorial seals, moved them to different positions and asked about dispatch and arrival on each version. All 16 readings returned the expected rectangle and original pixels. This counts both typed and printed questions in English and Chinese. Compare the [first record](examples/parcel-en-0.png) with the [second](examples/parcel-en-1.png). [The larger test](../temporary-letters/) includes the misreadings on edited multilingual paragraphs.

### Check words against a photograph

The first question was “What utensil is next to the cup?” The reader wrote [spoon](examples/coffee-en-evidence.eqg). Its [estimated area](examples/coffee-en-evidence.png) includes other objects. For “咖啡杯放在什么颜色的碟子上？” it named [red](examples/coffee-zh-evidence.png). The separate [agreement check](examples/coffee-zh-voices.png) flagged that question for review. Photograph by Rachel Michetti via [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html), CC0.

## Does the previous question change a fresh reading?

On the first 32 eligible InfographicVQA pages in the [planned order](protocol.md), we asked the first question, requested a short explanation where available, then asked the last and first questions afresh. We compared the three independent answers on each page against a separate reader with an immutable copy of the page.

All **96 of 96** fresh answers matched their controls, including feedback, visible glyphs and stops. 96 reached a stop. The model could take 32 follow-ups and stopped on 32. These checks establish isolation for these requests. We did not grade the explanations for factual accuracy.

On 128 transitions we checked every retained column in all 36 layers. The page and current dialogue shared storage on 128 transitions with an active branch. A second copy of that page would have required 357.8 MiB at the median, ranging from 335.4 to 360.7 MiB. These figures concern resident key and value arrays. New answers need temporary memory. During the comparison, peak GPU allocation was 17.48 GiB.

Operation | Trials | Median ms | Range in ms
---|---:|---:|---:
Inspect the original picture | 32 | 1984.4 | 966.1–19325.6
Open the page and ask the first question | 32 | 892.3 | 787.2–1258.1
Follow-up | 32 | 168.0 | 90.1–413.4
Fresh last question | 32 | 113.5 | 63.0–237.6
Fresh first question | 32 | 113.5 | 63.1–274.5
Open the independent control | 32 | 736.3 | 669.6–1284.0
Control, first question | 32 | 107.0 | 60.3–267.5
Control, last question | 32 | 109.6 | 62.1–1971.5

The comparison used one RTX 4090 D. Loading took 24.13 seconds. Every row starts after image inspection except the first. The controls used a previously opened page and ran in reverse question order. Keeping both conversation modes on one reader avoids a duplicate copy at rest. These timings do not establish a speed advantage over maintaining two memories.

## Reproduce the checks

Start with the [installation](usage.md) and the original [input collections](../open-sheet/protocol.md). We tested the reader in a clean selection of 337 files (164,852,511 bytes in the project, plus weights for the backbone, system fonts and dependencies). The browser run reached 17.90 GiB of peak GPU allocation. The recorded revision and hashes are in the [browser report](browser.json).

[Cache comparison](run.json) · [Independent checks](verification.json) · [Public examples](examples/) · [Reproduction code](../../../research/reading_desk/)

Benchmark prompts, replies and individual scores remain private. The desk does not guarantee correctness, establish a character history or verify the truth of an explanation. Keep the original document and compare citations against it.
