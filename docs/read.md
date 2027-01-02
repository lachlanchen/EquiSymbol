# EquiSymbol Read · 从原文中找答案

**[Read a page · 中英阅读器](https://lachlan.lazying.art/EquiSymbol/read-page.html)**　[See both Chinese scripts and the measurements](../evidence/stream-v1/coherent-reading/)

The combined version reads English, simplified Chinese and traditional Chinese in one session. Give it a paragraph of clear horizontal type. It estimates the direction of mildly tilted print. The check for a missing answer is optional. Inspect the original even if the reply looks plausible. Save the offline file once to use this reader without a network.

选择“英文”“简体”或“繁體”可试读一组图片，也可以输入自己的段落和问题。查看高亮原文，核对原迹和模型辨读的字形。选“保存双层 EQR”可保留两层字形。选“用作原文”可继续提问。收起选段的判断在中文上较弱，使用前请核实。

To open the same reader from Python, use `from equisymbol.coherent_reading.reader import Reader` in the examples below, or open the [command-line guide](../evidence/stream-v1/coherent-reading/#local-use).

**Check which number the answer comes from.** On a [real two-phase table caption](../evidence/stream-v1/paper-caption/), the reader got every character right and still picked the first count for both questions. Look at the surrounding clause in the original strip before relying on a number.

**请核对数字对应的是哪一项。** 在一段真实表注中，模型读对了全部文字，但两次都选了第一阶段的数字。请在原始字形中确认数字前后的说明。

## Original two-language reader

**[Open the reader · 打开阅读器](https://lachlan.lazying.art/EquiSymbol/read.html)**　[See the test and original outputs](../evidence/stream-v1/open-reading/)

Give the reader one paragraph and ask a question its words can answer. The answer includes the marks cut from the page, the model’s reading of them and a highlight in the source. It works in English and Chinese. The first download is about 52 MB. Everything you enter stays in the tab.

1. Choose **English** or **Chinese** for an example, or type your own passage. **File** accepts a picture or a saved glyph strip. Use a horizontal, single-column paragraph with clear contrast. Choose **IDs** only for this reader's own glyph numbers.
2. Type your question or give it a picture of the question. Choose **Find answer**. Leave the question empty and choose **Read only** to inspect all the marks.
3. Compare **Original marks** with **Model reading** and the highlighted interval. It can choose an unrelated phrase if there is no answer. A cut can include part of its neighbour. Check names, dates and quantities in the original.
4. Choose **Save both · EQR** to keep both layers in a reusable file. **Use as passage** puts the quoted strip into the next request. For one layer choose its PNG or open **Glyph streams and addresses** to save EQG. Some shapes have no number. The original pixels can still travel with the answer.
5. **Save offline** makes a clean, self-contained HTML file, about 70 MB. Open it in a recent browser with WebAssembly SIMD and compression streams. The file contains the model and examples. Your current passage and answers stay out of that copy.

Try asking *Where does the group meet on Friday?* about the English example. The question printed in the example asks about Tuesday. Compare the two highlights.

## When a picture is tilted

[Read tilted print · 阅读倾斜文字](https://lachlan.lazying.art/EquiSymbol/read-angle.html) estimates the orientation of each picture before reading. Use one horizontal passage with a small tilt. Choose **Save offline** to keep a copy. [Original outputs and limits](../evidence/stream-v1/slanted-print/)

## When a passage may have no answer

[Try the optional support check · 试用原文判断](https://lachlan.lazying.art/EquiSymbol/read-evidence.html)　[All results](../evidence/stream-v1/evidence-pass/)

Choose **English** and ask the pictured question. Keep the page, switch the question to text and ask *Who founded the museum?* The reader withholds a suggestion. **Inspect withheld quotation** reveals the phrase it would have shown. Save either layer or both. A refusal can hide a correct reply. This model was most useful in English. On a separate Chinese test only 19 of 179 displayed answers were exact.

选择英文示例并查找答案。保留原文，把问题改成 *Who founded the museum?*，再试一次。选择「查看被放弃的选段」可以核对模型原本选中的文字。模型也可能放弃正确答案。独立中文测试中，显示的 179 条答案只有 19 条完全匹配，请务必核对原文。

## 繁體中文

[開啟繁體版](https://lachlan.lazying.art/EquiSymbol/read-traditional.html)　[實際畫面與測試結果](../evidence/stream-v1/script-twins/)

選「繁體」範例並按「查找答案」。把問題改成「大家下午去哪裡參觀？」再試一次。對照「原跡」和「模型辨讀」，就能看出圖中的字和模型讀到的字有沒有差異。「儲存雙層 EQR」會同時保留兩者。讀回時可將檔案放入原文欄，按「只讀取」檢查字形。繁體版會合併部分字形來理解原文，仍按畫面中的寫法回答。遇到一字多義，請核對原文。儲存離線版約需 75 MB。

The [Traditional Chinese edition](https://lachlan.lazying.art/EquiSymbol/read-traditional.html) accepts all four input methods. The question reader compares forms such as 書 and 书 under the same key and keeps the original script in the answer. It adds 1,834 recognizable forms. Save offline from that edition to keep its camera. The Python instructions below continue to use the original camera.

## 中文用法

第一次打开时会下载约 52 MB 的模型。点击 **中文** 切换界面。直接输入一段文字和问题就能用，也可以分别选用图片、字形文件或本模型的字形编号。图片宜选横排、单栏、清晰的一段文字。模型在当前设备上运行。

选择中文示例，点击 **查找答案**，再把问题改成「大家下午去哪里参观？」。上午和下午的答案在原文的不同位置。看一看高亮，再对照原迹和模型辨读，尤其注意专名、数字和边缘笔画。原文没有答案时，模型仍然可能选出一段无关文字。

只看字形时，问题留空，点击 **只读**。用 **保存双层 EQR** 留下原迹和辨读结果，可以重新打开，也可以直接点击 **用作原文** 继续提问。遇到没有编号的字形也能保留原图。点击 **保存离线版** 就能把带模型的网页存到本地。离线网页不包含当前输入的材料。

[![A pictured notice, a pictured Chinese question and the two answer strips](../evidence/stream-v1/open-reading/examples/desktop-zh.png)](https://lachlan.lazying.art/EquiSymbol/read.html)

## Run from a checkout

After cloning the repository with its [model](read-5fd06c127744aed7.eqm), run these commands from the top level. The first creates a standalone HTML file with Python alone. Choose a new destination for each export. For the command line and Python interface use Python 3.10 or newer with Pillow, and a recent Node.js with WebAssembly SIMD. No GPU, server, API key or external model download is needed.

```sh
python3 tools/offline_reader.py EquiSymbol-Read.html
examples=evidence/stream-v1/open-reading/examples
python3 tools/read_glyphs.py --page "$examples/en-page.png" --question "$examples/en-question.png" --out tuesday
python3 tools/read_glyphs.py --page "$examples/en-page.png" --ask 'Where does the group meet on Friday?' --out friday
python3 tools/read_glyphs.py --page friday/reading.eqr --out reopened
```

Each directory contains `reading.eqr`, the two EQG layers, a record of the selected interval and, for displayable sizes, both PNGs. A reading made entirely of named glyphs also has `ids.json`. Use the EQR to preserve unfamiliar shapes. A single EQG can carry only one of the two layers.

```python
from pathlib import Path
from tools.read_glyphs import Reader

samples = Path("evidence/stream-v1/open-reading/examples")
with Reader() as reader:
    reply = reader.read(samples / "zh-page.png", "大家下午去哪里参观？")
    print(reply.text, reply.record["bounds"])
    again = reader.read(reply.eqr)
    assert again.eqr == reply.eqr
```

The paragraph and question together can occupy at most 960 marks. The model selects up to 96 consecutive marks. It learned to extract answers in already answerable passages. It does not generate a new explanation. Use the [other reading tools](reading.md) for longer documents, tables or open writing. The [source notices](../equisymbol/open_reading/ORIGINS.txt) describe the training data and the multilingual initialization.
