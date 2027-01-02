# Glyph Studio · 字形工作台

[读图与输出](#读图与输出) · [Installation and check](../evidence/stream-v1/studio-port/) · [Recorded session](../evidence/stream-v1/studio-ink/) · [CPU web edition](https://lachlan.lazying.art/EquiSymbol/read-page.html)

**On the training workstation**, run `ilm-unified` for this version with its built-in example. The **EquiSymbol Glyph Studio** desktop shortcut now opens the [illustrated edition](illustrated.md) with drawing detection and calculation. That edition omits the example button. It loads one writing model and opens a browser tab. Use `ilm-unified --no-open` to get the loopback address in the terminal. Press Ctrl+C there when finished. If the GPU is busy you can still [read a page in the browser](https://lachlan.lazying.art/EquiSymbol/read-page.html) or use the CPU-only `--mode read` command. The web edition uses its own smaller reader.

[![Model reply and its original location on a two-column notice](../evidence/stream-v1/studio-ink/examples/desktop-page.png)](../evidence/stream-v1/studio-ink/examples/desktop-page.png)

## Ask and check

1. Choose **Ask a page**. Paste text in Passage or drop in a picture. Type the question, paste a screenshot, or open a saved question. Each field accepts its own format. **Try a two-column notice** fills both fields with an example. Run it.
2. Compare the answer with the original strip and the marks underneath. The answer model chooses a continuous part of its reading. It can choose the wrong words or refuse even when the passage contains the answer. Several locations can have the same reading. The first match is the downloaded citation.
3. Inspect the page by dragging over its marks, or use the numbered interval. Endpoints in the interface are inclusive. Choose **Use as input** or **Use as question**. The strip moves as glyphs. It retains both tracks even when plain text would lose a drawing. **Save glyphs** downloads an `.eqr` file you can reopen later.
4. For English to Chinese translation, select **Translate**. Inspect the resulting glyphs. Translation generates a new sequence and can change a fact. It has no source citation. Use **Read only** to inspect a picture or to preserve typed symbols without asking a question.

### How the page is read

| Material | Option | What to check |
|---|---|---|
| A paragraph or a screenshot | Single column | Read the highlighted words in the original picture. |
| A directory with two columns | Detect two columns | Check that the columns stay separate. |
| Thin Chinese print | Fine strokes | Experimental. Check characters at the answer. |
| German, Spanish or Vietnamese print | Accented Latin | Check accents and word boundaries. |

You can mix text with one to eight local drawings. Type `{1}` where the first drawing belongs, repeat it if needed and use `{2}` for the second. Choose **Add a glyph without a name**. Load the drawings in that order. The optional temporary addresses let the writer refer to an unlisted form by its exact appearance in this request. Two variants of a character can have different addresses. Different characters can share a printed outline. This mode does not translate, identify or date a new sign.

[![Question with two unfamiliar drawings and the resulting answer](../evidence/stream-v1/studio-ink/examples/desktop-unlisted.png)](../evidence/stream-v1/studio-ink/examples/desktop-unlisted.png)

For example, the [original screenshot](../evidence/stream-v1/studio-ink/examples/desktop-unlisted.png) shows a question about two [historical drawings of 樊](../evidence/stream-v1/studio-ink/). The reader returned the drawing assigned to the north gate. With those drawings reversed it returned the other one. A square in the plain-text preview stands for a mark with no local name. The image and the saved stream keep its appearance.

## From a terminal

Run in a directory where the requested output names are new. Use PNG or JPEG for a picture. You can also use UTF-8 text, a JSON array of native vocabulary IDs, or one- or two-track streams. Use IDs from this model’s native vocabulary. The application preserves unnamed marks in the packet. A printed fallback code means the font did not supply a shape.

```bash
ilm-unified --text 'The riverside pool opens on 18 June. The indoor pool will reopen on 30 July.' \
  --question 'When will the indoor pool reopen?' --out pool
ilm-unified --file pool/answer/reading.eqr --mode read --out back
ilm-unified --file "$HOME/ProjectsLFS/RadialSpacesLearning/evidence/stream-v1/pictured-reading/examples/columns.png" \
  --layout columns --question 'Where does the afternoon tour start?' --out tour
```

The first question returned **30 July**. The saved strip gave the same answer on reopening. The third returned **north gate**. Here’s a typed example with two unusual marks. Keep temporary addressing turned on.

```bash
ilm-unified --text 'The seal at the north gate is 𓁺. The seal at the south gate is 𒀸.' \
  --question 'What is the seal at the north gate?' --temporary --out seals
```

The answer contains [one visible sign](../evidence/stream-v1/studio-ink/examples/type-north-0-answer.png). A blank or square in the terminal’s text field can still accompany a complete picture. [Inspect the recorded runs](../evidence/stream-v1/studio-ink/commands.json).

| Output | Contents |
|---|---|
| `answer/reading.eqr` | The model’s output. Reopen this to use the answer. |
| `citation/reading.eqr` | The first matching occurrence. Its original track is cut from the page. |
| `input/reading.eqr` and `question/reading.eqr` | Both inputs, including the camera’s proposed marks. |
| `original.png` and `reading.png` inside each folder | Visible strips. Keep the EQR for reuse. A PNG alone cannot preserve both planes and boundaries. |
| `trace.json` | Actual choices, matching intervals and stop. Offsets here start at zero and exclude the right endpoint. |

The command prints a JSON object. Status `declined` means the first decision was to stop. The reply file will be absent. A limit or incomplete translation exits with code 3. File and model errors exit with code 2. A read-only operation puts the stream in `input`. Whole page requests fit within a 1,536-position context that also reserves space for the response. Use a smaller passage if the complete request does not fit.

## 读图与输出

在训练工作站上运行 `ilm-unified` 打开带内置样例的版本。桌面上的 **EquiSymbol 字形工作台** 现已更新为[图文版](illustrated.md#用整张图片提问)，可检测图形或列式计算，未内置样例。选择 **页面问答**，直接输入正文和问题就能用。也可以粘贴截图、拖入图片，或打开上一次保存的字形流。正文和问题可以用不同格式。**试读一张双栏通知** 会载入一张双栏图片和一个问题。

答案下面可以对照原图和模型识读的字形。选中一段，点击 **用作输入** 或 **用作问题**，就能继续读。点击 **保存字形流** 下载 `.eqr` 文件。遇到没有编码的字形，请保留这个文件。复制文字可能丢掉字形。

选择 **只读** 可检查排版和识读结果。**翻译** 目前用于短篇英译中。页面问答只从给出的文字中摘取一段。它可能选错位置、误读文字或漏掉答案。请核对原图。使用完毕，在启动它的终端按 Ctrl+C 释放显存。
