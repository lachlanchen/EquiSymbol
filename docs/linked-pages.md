# Read a page once and ask again

[Glyph Studio](illustrated.md) · [Example job list](../evidence/stream-v1/studio-batch.jsonl) · [Local checks](../evidence/stream-v1/field-batches/) · [Compare solutions](../evidence/stream-v1/calculation-paths/) · [中文](#批量处理)

On the training workstation, open **EquiSymbol Glyph Studio** or run `ilm-glyph-studio`. You can paste a notice, ask about a photographed page, or open a saved reading. The paired file keeps both the original marks and the proposed reading. A drawing can survive even when it has no name. Check each answer against the highlighted source.

## Two questions about one photograph

Save a clear printed timetable as `page.png` beside a new UTF-8 file called `jobs.jsonl`. Put each request on its own line. Use the questions that fit your page.

```jsonl
{"mode":"read","page":{"file":"page.png"}}
{"mode":"quick","page":{"reply":1},"question":"When does the first bus leave?"}
{"mode":"quick","page":{"reply":1},"question":"Where does the last bus stop?"}
{"mode":"read","page":{"reply":2}}
```

`read` prepares the page on the CPU. The next two lines use the same saved glyphs at the original resolution of the proposed cells. The fourth line reopens the first reply. The application passes the two image layers directly. Choose `answer` in place of `quick` for a cited answer from the 4B writer. Its first request takes longer because it loads the weights. The command releases those weights on exit.

```bash
ilm-glyph-studio --batch jobs.jsonl --out my-readings > results.jsonl
```

Use a new destination every time. Each line returns a JSON object with `line`, `status`, `text`, and, when available, a `stream` path relative to the destination. A `complete` field records whether the operation produced a finished stream. It says nothing about factual correctness. For a quick quote, `accepted: false` signals weak support. Even accepted quotations can be unrelated to the question. A rejected request has an `error` field.

Open `my-readings/0002/answer/reading.eqr` to reuse that answer. Inspect `original.png`, `reading.png`, the two `.eqg` layers and the request's `trace.json`. In a read-only job the paired file is under `input/`. The folders can also contain a question, a separate citation and reversible token IDs. A very wide glyph stream may lack a PNG preview. The `.eqr` file is the source for reuse.

## Try it without an image

Run this in a terminal. The first request quotes a typed notice, the second reads the quotation, and the third works through a problem in English.

```bash
ilm-glyph-studio --batch - --out first-reading <<'JOBS'
{"mode":"quick","page":"The riverside pool opens on 18 June. The indoor pool will reopen on 30 July.","question":"When will the indoor pool reopen?"}
{"mode":"read","page":{"reply":1}}
{"mode":"work","page":"The library has 14 boxes of 8 books each. It lends 37 books. How many books are left?"}
JOBS
```

For a longer example, run `ilm-glyph-studio --batch evidence/stream-v1/studio-batch.jsonl --out notice-results` at the repository root. It reads two printed notices, compares the same information supplied as tokens and paired streams, and changes tasks within a single process. The [example images](../evidence/stream-v1/single-writer/examples/) are reprintings made for inspection.

## Use just part of a reading

An input can also be made from **parts**. A part gives an earlier reply or a saved `.eqr` file and a half-open interval. Count the first glyph as 0. Take positions from both the original layer and the proposed reading. A glyph index can differ from a Unicode or token offset. Check the pictured cells before making a change.

Here the page is line 1 and the question is line 2. The first two calls convert the complete print into glyphs automatically. The next request changes a single digit for a controlled test. The reader still sees a page and a question.

```jsonl
{"mode":"read","page":{"file":"single-writer/examples/notice0-page.png"}}
{"mode":"read","page":{"file":"single-writer/examples/notice0-ask.png"}}
{"mode":"read","page":{"parts":[{"reply":1,"take":[0,69]},{"reply":1,"take":[28,29]},{"reply":1,"take":[70,76]}]}}
{"mode":"answer","page":{"reply":3},"question":{"reply":2}}
```

Run the [complete twelve-line file](../evidence/stream-v1/notice-glyphs.jsonl) from the checkout with `ilm-glyph-studio --batch evidence/stream-v1/notice-glyphs.jsonl --out changed-reading`. Its picture paths are relative to `evidence/stream-v1`. The first pool opens on 18 June and the indoor pool reopens on 30 July. The first edit substitutes the one from 18 for the zero in 30. The next edit brings over both digits. These requests intentionally present different evidence. Other modes do not edit the original notice.

In the installed test the replies followed the data across five calls. The replies to the initial, one-digit, two-digit and restored pages read **30 July**, **31 July**, **18 July** and **30 July**. The fifth request used the initial reply itself as a new page and returned **30 July**. This is an authored check of a change to the reading.

The same operation works for a drawing. The final three lines insert a historical form of 樊 between two letters and recover it. The returned marks in the [original checks](../evidence/stream-v1/reusing-ink/) are available for comparison. This demonstrates transport of the image. It gives no historical identification. Use up to 32 parts, 4,096 marks and 32 million total pixels across both layers.

## Request fields

| Job | Fields | What to check |
|---|---|---|
| `read` | page | Compare the photograph with the proposed reading. |
| `quick` | page, question | CPU. Always proposes a location when it can read the page. Inspect the support and highlight. |
| `answer` | page, question | The 4B writer can decline. Check the cited marks. |
| `translate` | page | English or Chinese. Check names, quantities and omissions. |
| `work` | page | Equations and the final number. Check that each operation matches the wording. |
| `number` | page | One number, which can differ from the worked answer. |
| `recall` | page containing only the question | Uses memory. There is no citation. Only 94 of 768 pictured questions received a whole reference answer in the [measured comparison](../evidence/stream-v1/direct-questions/). |
| `paths` | page, optional ordinal | Compare nine attempts. Only the first strip with the winning number is returned. Review every path in the trace. |

Use a plain string for typed text. Use `{"file":"bus.png"}` for a local picture, UTF-8 text file, JSON list of native IDs, EQR or EQG. Use `{"tokens":[870,13]}` for this reader's own IDs. Use `{"reply":1}` to reuse the completed stream from line 1. A saved stream from an earlier file is an ordinary file input. The reader verifies the result bytes before passing a reply to the next request.

Omit `layout` for ordinary horizontal print. Use `columns` for two columns. The `read` and `answer` modes also support `strokes`, `letters`, `spaces`, `arthan` and `artlatin`. The final two select a drawing on a line of Chinese or Latin print. For questions with a new symbol, try `temporary: true` on an ordinary page question with `answer`. Some marks still have no usable reading.

Work only with trusted job lists. File paths are relative to the list's directory, or the current directory with standard input. Keep source files below that directory. The limit is 500 lines, 512 KiB per line and 16 MiB per file. One-based numbering includes malformed lines. Check the exit status. Zero means the command completed all requests, 2 denotes an invalid request or file error, and 3 indicates incomplete output. Interrupt with Ctrl+C. Earlier results remain on disk. Keep the entire output directory private when handling sensitive material.

## 批量处理

在训练工作站打开 **EquiSymbol 字形工作台**。可以直接输入文字，也可以打开截图或之前保存的字形流。命令行一次处理多行，各行共用同一个已加载的模型。下例只使用 CPU。第二行直接读取第一行答案的字形文件。

```bash
ilm-glyph-studio --batch - --out bus-reading <<'JOBS'
{"mode":"quick","page":"南站的接驳车每天上午七点出发。北站的接驳车每天上午八点出发。","question":"北站的接驳车几点出发？"}
{"mode":"read","page":{"reply":1}}
JOBS
```

右侧的识读结果可能与原图不符，请核对高亮位置。快速摘录可能从不相关的页面选出一段话。使用 `answer` 时，模型可以拒答。单独提问用 `recall`，这种回答没有引文，事实可靠性较低。保留 `reading.eqr` 就能在下次提问时用到原始笔画。

### 使用部分字形

用 `parts` 可以拼接一段新输入。每个 `take` 从 0 开始计数，包含左端，不包含右端。两层图片一起选取。这个编号和图形界面的编号不同，界面从 1 开始，也包含右端。在[示例](../evidence/stream-v1/reusing-ink/)中，只换最后一个数字，模型就把 30 July 改答成了 31 July。即使某个字形没有编码，原始笔画也能保存下来，供下次使用。
