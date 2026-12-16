# Read a printed page as a glyph stream

[中文](#在浏览器里看模型读到了什么) · [Writer](browser-writer.md) · [Python](lines.md) · [Evaluation protocol](../evidence/stream-v1/page-encoder/writing/glyph-law/student/browser/reader/protocol.md)

The optional **writer-lines.html** edition adds a 247,220-parameter line reader to the compact visual writer. Open the file in a browser with WebAssembly SIMD. In **Image**, choose a picture or try one of the printed samples. Open the crop inspector and select a mark. The left picture shows the original cut, the right one the input to the language model. The orange rectangle marks the location in the page. **Write** runs the model and **Show text** attempts to read the resulting pictures.

| Input file | Printed question |
|---|---|
| [Chinese to English](../radial/offline/line_hill.png) | Translate into English. 山上有一座房子。 |
| [English to Chinese](../radial/offline/line_noon.png) | 请翻译成中文。 The rain stopped at noon. |

The samples contain input pixels only. The same path processes uploads. The query options `?print=hill` and `?lang=zh&print=noon` select a sample when opening the edition. Adding `&run=1` begins writing.

## What the model sees

* **Print · keep lines** is the default for horizontal print. The network locates centres and predicts eight visual digits per position. Six checks can recover a valid code when up to two digits are wrong. Decoding can still select an incorrect glyph. Unassigned positions retain their original pixels. Blank space has a separate detector. A visual return separates successive nonempty lines.
* **Print · join lines** omits the return. Use it when line endings reflect the page width.
* **Original cuts** keeps the measured rectangles and line changes. Try it for unusual spellings or signs beyond the type inventory. Missing or merged cuts remain possible.
* **Spacing only** uses the geometric camera, including its vertical layout option. The whole-image checkbox keeps a single sign or drawing together. Saved glyph sheets go straight to the frame reader.

For precise historical shapes, preserve the original file and inspect its rectangles. The line model targets horizontal single-column print. It cannot guarantee recognition of handwriting, ancient scripts, tables, curved pages or small characters. A proposed glyph can erase a meaningful visual difference. The original crop remains available even when the proposed identity is wrong.

## Use the intermediate state

Inside the offline page, a File, Blob or decoded RGBA page can go to `scan`. It returns the actual proposed cells. Each measured hit links its original crop to the zero-based working position. A layout-only position has a null address. Source rectangles use left and top inclusive, right and bottom exclusive, in pixels of the decoded page.

```js
const pen = window.EquiSymbolWriter
const file = document.getElementById("question-file").files[0]
const scan = await pen.scan(file, "lines")
const reply = await pen.write(scan.cells, {maximum: 192})
const reading = await pen.read(reply)  // optional
```

To keep a specific form untouched, replace its proposed cell with the observed pixels. A question can combine printed language and one or more such images. This example passes a question and the unaltered measured stream to the writer.

```js
if (scan.route === "learned") {
  const source = scan.cells.slice()
  for (const hit of scan.hits) source[hit.position] = hit.original
  const question = await pen.prepare("What is shown?")
  const answer = await pen.write(question, {source, maximum: 64})
}
```

The interface accepts the request even when the model lacks the knowledge to answer it. A copied sign, a correct reading and an accurate explanation require separate evaluation. The `read` method can leave text positions unresolved.

## Limits and reproduction

The learned path accepts up to eight million pixels, 128 detected lines and 32,768 normalized columns summed across the page. Cut geometry, total cropped area and the writer's 1,024-position limit including field controls constrain individual requests. The writer can emit at most 256 actions including retained history. The detector uses 4 MiB of WebAssembly memory in addition to the writer's 48 MiB. The host also holds decoded pixels and weights. There are no calls to a language service. Saving or sending a draft shares the inputs embedded in it.

Build from a trusted original HTML file matching the current [base edition](browser-writer.md). Supply its SHA-256 independently. This requires the trained line model, Clang and a WebAssembly linker. The output directory must be new.

```sh
python -m radial.build_line_pen writer.html "$WRITER_SHA256" local-page-edition
```

The builder leaves the original writer payload unchanged. It adds a detector, line controls and the two sample pictures. Read the [tile proof](https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/references/line_halo.md) for the memory boundary and its limits. The [comparison code](../research/glyph_law/student/browser/reader/verify.py) checks raw pixels, locations, the resulting inputs and independent free replies separately.

## 在浏览器里看模型读到了什么

打开带行识别功能的 **writer-lines.html**，选择 **图片**，上传一张印刷文字图片，或试用“汉译英”和“英译汉”的示例。点击原图中的字，或拖动滑块。橙色方框标出原图位置，下面左侧是实际切片，右侧是语言模型收到的字形。点 **开始书写** 让模型生成回答。点 **显示文字** 尝试把输出字形读成文字。两个示例只保存了问题图片，回答由本机模型现场生成。

默认保留换行。如果原书只是因为版面宽度而折行，可改用“印刷 · 连续”。研究古文字或异体字时可用“原图切片”保留原始笔画。竖排或陌生字形可以试试“只看间距”。单个字也可以勾选“把整张图片作为一个字形”。已保存的字形表自带边界。

截图里的字即使没有对应的编码，也能作为像素进入模型。模型有时会把相似的字误认成另一个字，也可能把多个字切在一起。对照原图可以区分切分、识别和回答三个环节的错误。能复制字形，并不表示模型了解这个字的含义或演变历史。
