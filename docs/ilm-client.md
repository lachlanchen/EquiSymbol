# Use the running reader from another program

On a workstation with the [local reader and its weights](document-reader.md), start `tools/ilm` in one terminal. Leave it in the foreground. The same model serves the [browser](http://127.0.0.1:8269/) and the Python client. Neither requires an image when you ask a question. The client uses Python’s standard library. Only the server loads weights.

The following examples run from the checkout in a second terminal.

```bash
tools/ilm-read --list
tools/ilm-read --mode discuss 'Translate into English: 这座桥是去年建成的。'
tools/ilm-read --mode discuss --document evidence/stream-v1/document-desk/sources/notice.png \
  '字形设计课几点开始？' --follow '谁教字形设计课？' --out workshop
```

Check [the actual question sheet](../evidence/stream-v1/document-desk/sources/notice.png) against the written reply. The output folder contains one directory per turn (`01`, `02`). Each includes an answer image, a stream of visible marks (`written.eqg`), the decisions that produced them and a record with SHA-256 digests. Each new run needs a fresh directory. Leave out `--out` to print just one JSON line per turn.

## Read a Chinese web screenshot

On a research workstation with the private [screen adapter](../evidence/stream-v1/mark-transfer/), start the server with `tools/ilm --screenshot`. In another terminal run

```bash
tools/ilm-read --mode screenshot --document evidence/stream-v1/document-desk/sources/notice.png \
  '字形设计课几点开始？' --out screen
```

The small reader magnifies likely lines. The companion writes an answer from the pictured lines and question. The selected view is in `screenshot-view.png`. Check it against the original. An omitted line can change the answer. Try `--mode wide` for a view of the full page.

## Paste text as the page

In the browser, choose **Paste text** under Source. Paste a passage and choose **Use passage**, then enter the question separately. To check the image the model read, open **Inspect input and output** below the reply. Choose **Edit text** to revise the source. Applying an edit begins a new conversation. A follow-up keeps the previous source.

You can also open a UTF-8 `.txt` file. The server accepts up to 8,192 characters per text field. A particular reader can have a smaller limit. Use a short passage with a specific question.

```bash
tools/ilm-read --mode discuss 'How many pages did the visual writer get right?' \
  --passage 'The small reader found both dates on 61 pages. The visual writer found both on 35.' \
  --out comparison-note
```

In Python, pass the wording as a string, or use `reader.ask(question, Path("note.txt"), mode="discuss")`. The [original comparison](../evidence/stream-v1/printed-fields/) explains the two measures. You can use a saved `page.eqg` as a new document to send the pictured passage back without transcribing it.

## Copy an answer in its original glyphs

Start `tools/ilm --cpu --highlight` to open the passage reader alone, or use `tools/ilm --workspace` for the local collection of reading tools. On a machine without a GPU, `tools/ilm --cpu --workspace` also opens the native writer and the long passage search. In the browser choose **Quote a Chinese passage**, paste one paragraph as the source and enter the question separately. Change a time or place in the paragraph and ask the same question again.

```bash
tools/ilm-read --mode highlight '校车什么时候出发？' \
  --passage '学校公告：校车每天下午四时从东门出发，到市中心车站。' --out bus
tools/ilm-read --mode highlight '校车什么时候出发？' \
  --document bus/source.eqg --out from-ink
```

For a photograph of horizontal Chinese print, try `tools/ilm --cpu --camera` on a workstation with the optional [Flow camera](../evidence/stream-v1/paper-margin/README.md) installed. Use the same `highlight` mode and pass `--document page.jpg`. The camera measures line marks and trims the white paper between them. It leaves typed paragraphs, ID lists and explicit glyph boundaries alone. The browser shows the selected area. Check it against the source, especially near a line break. Adding a border can affect the result. The camera makes no spelling or correctness guarantee.

`answer.eqg` holds the actual marks copied from a single interval. Open `answer.png` to read them and `excerpt.png` to inspect the selection. In Python, `reply.record["location"]["answer"]` gives the start and the exclusive end, counting from zero in the displayed order. For a picture these positions count detections. Check `source-marked.png` for missing lines or a bad cut. With text or native token IDs the client also returns the chosen slice of the supplied text. With a picture or glyph stream, `reply.text` is empty (`None`) even if you can recognize every letter.

The [comparison on 96 articles](../evidence/stream-v1/visible-cut/) concerns short, answerable Chinese questions. Use at most 128 marks for the question and 8,192 for the passage. The reader **always selects a span** if it can read the page. If the answer may be missing, check the source before acting. For a document with a long introduction, try `--mode navigate` to inspect where the search placed the evidence. For a response written in different words use the writer in the GPU workspace.

## Check a quotation across a long passage

On the workstation, start `tools/ilm --cpu --passages` or include `--passages` in the GPU workspace command. Choose **Read a whole passage** in the browser. Paste a passage or drop in a clear picture of one block of English or Chinese print. Ask a question that can be answered by a short quotation. The reader compares overlapping sections automatically. It accepts up to 4,096 marks for the passage and 256 for the question. A quotation can include up to 96 marks.

```bash
tools/ilm-read --mode passage 'Where will the astronomy club meet?' \
  --passage 'On Friday, the astronomy club will meet in Room 207.' --out meeting
tools/ilm-read --mode passage 'Where will the astronomy club meet?' \
  --document meeting/source.eqg --out second-reading
```

Try a different room number and check whether the selection follows it. Use `meeting/excerpt.png` to see the quotation in context and `meeting/source-marked.png` to see its location on the whole page. The [meeting announcement](../evidence/stream-v1/quote-or-silence/desk-questions.json) is an interface example.

**Always check the source.** The experimental reader proposes a quotation even on a page that doesn't answer the question. A warning appears below a threshold fitted to training material. Crossing that threshold tells you how the model scored the passage. A confident proposal can still be wrong.

* `answer.eqg` preserves the selected marks as the reader saw them. Its companion `answer.png` uses pale lines to keep the marks apart when reopened.
* `reading.eqg` and `reading.png` show how the model read those marks. Recognition can substitute a more familiar shape for a rare one. Keep the original when this distinction matters.
* `record.json` gives the selected interval and the supporting view. In Python, use `reply.record["attention"]` and `reply.record["location"]["answer"]`. Coordinates are zero-based with exclusive ends. Page positions count detected marks, which can omit or combine characters.

## Check a receipt against its original lines

For a public checkout, use the [standalone CPU reader](receipts.md). It also accepts batches of images and needs only weights supplied in Git.

Start `tools/ilm --cpu --receipts` or use the existing `--workspace` service with receipt weights installed. Choose **Read receipt amounts** in the browser and open one upright PNG, JPEG, WebP or positioned EQP. The reader takes the whole photograph. No question, cropping or store name is required. Use the file from a second terminal with

```bash
tools/ilm-read --mode receipt --document receipt.jpg --out reading
```

The command creates a private directory. Compare each reported amount with the selected line. For example, `total.png` shows the glyphs that the pen wrote, and `total-source.png` shows the unaltered crop. Each also has an EQG file. The shaded page is an overview. The coordinates in `record.json` refer to the full upright image, with the right and bottom edges excluded.

```python
from pathlib import Path
from ilm_client import Reader

reply = Reader().receipt(Path("receipt.jpg"))
print(reply.summary()["amounts"])
for field in reply.record["fields"]:
    print(field["name"], field["status"], field["box"])
```

The five fields are subtotal, tax, total, cash and change. Numbers stay as written, including punctuation. An absent or incomplete field returns `null` in the summary. A question mark in the picture means the model declined to choose a location. A printed zero is a different answer. The per-field ranges partition the combined `answer.eqg` without adding any marks between fields. Do not treat the concatenation as a single number.

The reader was trained on [CORD receipts](../evidence/stream-v1/detector-transfer/). It can read a discount as tax, merge two lines or miss a printed zero. The [worked example](../evidence/stream-v1/detector-transfer/photograph.md) contains both a correct total and a wrong tax. Verify the line and the amount on the receipt. No currency is inferred and the reader never posts a transaction.

## Read a PDF

For a PDF you can specify the exact page. Page numbers start at the first sheet of the file, including any cover.

```bash
tools/ilm-read 'What is the title?' --mode discuss \
  --document paper/visual-language/nature.pdf --page 1 --out title
```

Use `--mode extract` with a page for the small native reader. This also works with a CPU server started with `tools/ilm --cpu`. Its quotation consists of the selected marks. The text is an optical estimate. The writer can also inspect the whole page with `--mode wide` or a close view of selected lines with `--mode guided`. These replies contain newly written marks and may disagree with the page. The companion uses an 8B Qwen3-VL backbone. See the [comparison of the three approaches](../evidence/stream-v1/document-desk/).

## Read two pages together

For a table on one sheet and its notes on another, choose **Two pages by number** after opening a PDF or selecting a book. Use the physical page numbers in the file. The view keeps both sheets intact in document order. Open the preview to check the small print. The writer has the same visual budget as for a single page, so closely spaced marks can merge.

```bash
tools/ilm-read 'Which result on these pages measures reading accuracy?' \
  --mode discuss --document paper/visual-language/nature.pdf --pages 3 4 \
  --follow 'Which samples were used?' --out comparison
```

From Python, use `reader.ask(question, path, spread=[3, 4], mode="discuss")`. The same sheets remain in view for `reader.follow(...)`. The two page numbers are in `reply.summary()["pages"]`. In `reply.record["citation"]["sheets"]`, each original raster has a pixel hash and a rectangle in the combined view. The `page` field names the first sheet for older clients.

With `tools/ilm --search-pdf`, you can also try `--spread two` for the highest two individual scores or `--spread pair` for the highest joint direction. Each method sees a picture of your question. Both can omit the pages you need. Check the two addresses before trusting a reply. The server can reuse one PDF's visual index for up to two minutes between requests. See [how the two choices are tested](../evidence/stream-v1/reading-spreads/protocol.md).

## Python

```python
from pathlib import Path
from ilm_client import Reader

reader = Reader()
page = Path("evidence/stream-v1/document-desk/sources/notice.png")
a = reader.ask("字形设计课几点开始？", page, mode="discuss")
print(a.text, a.stop, a.seconds)
if reader.can_follow:
    print(reader.follow("谁教字形设计课？").text)
if a.complete:
    Path("reply.png").write_bytes(a.picture)
    Path("reply.eqg").write_bytes(a.glyphs)
```

Pass a string for typed language, a list of integers for native token IDs, a `Path` for a PDF or image, or bytes for an image or a saved glyph stream. A positioned stream (`.eqp`) preserves two-dimensional placement. A strip (`.eqg`) preserves the ordered shapes. When the answer consists of historical drawings, use `a.picture` or `a.glyphs`. A missing text field does not mean the image is empty.

The command accepts `--ask-file` for a picture of the question, `--ids` for a list of IDs and `-` for words read from standard input. Choose `--book NAME` to ask about a configured book or `--book '*'` to search the collection. Check the selected page and the marks before relying on any answer. New documents can be scanned in memory with a server started with `--search-pdf`.

## Compare five pages of a book

Start the local server with `tools/ilm --library --semantic` or `tools/ilm --workspace`. Select **Read a page**, choose a specific volume and set **View** to **Compare five pages**. The 2B encoder compares the pictured question with the pages of the book. The 8B model checks the five strongest candidates separately before answering from one sheet. The page number and alternatives let you return to a different candidate.

```bash
tools/ilm-read --mode wide --book evolution-2 --compare-pages '書中怎樣解釋「月」？' --out moon
```

In Python, pass `compare_pages=True` with `mode="wide"` and `book="evolution-2"`. Inspect `reply.record["citation"]["rank"]["results"]` for each candidate's page, initial rank, comparison and final score. These scores order the pictures. They are uncalibrated. A plausible answer can still refer to a different entry. To choose a page yourself, replace `--compare-pages` with `--page NUMBER`.

The additional check took about five seconds per request on the [tested books](../evidence/stream-v1/reading-evidence/). The same study found much less support for it on long reports. It is available only for individual volumes in the local library.

## Look up a dictionary entry

Start the server with `--fields` on a machine with the three local English dictionaries. Run `tools/ilm-read --list` to see each edition’s tasks. Choose `entry` for a heading or `date` for the printed date code in Ayto. A date code belongs to this dictionary’s entry. It cannot establish the first use of a word.

```bash
tools/ilm-read --mode entry --edition ayto 'library'
tools/ilm-read --mode entry --edition ayto --suggest 'library' --out possible-entry
```

The first call can decline. A `unique` task requires a single match between the visual reading of the query and that of a heading. Both readings can be wrong. When only suggestions are available the reply has status `suggestions_only` and includes no entry. The second call explicitly allows a similar spelling. In Python pass `suggest=True` or select **Show approximate matches** in the browser. Inspect the returned heading and its original page before relying on it. A suggestion can point to an entirely different word.

## Get a drawing series and a short answer together

Start `tools/ilm --library --history --semantic` on the workstation with the installed editions. Select **Drawings and a fact**, choose one history volume and ask about a character. A typed question becomes a picture automatically. The same field accepts the picture itself, a glyph stream or native IDs.

```bash
tools/ilm-read --mode inquiry --edition evolution-2 --out history-reply '“馬”的字形描画了什么？'
```

This example shows the request syntax. Search may find the wrong character. Check the heading and labels on `original.png` before treating the answer as evidence. Click **Ask about this page** to keep that page for a different question. If the column reader recovers a series, `history.eqg` contains the original drawings in print order. `inquiry-written.eqg` contains the model's short answer. A completed answer alone says nothing about the completeness of the drawings. The [48-question comparison](../evidence/stream-v1/history-inquiry/) records each part separately. The combined command uses a pretrained image encoder and writer. **Historical forms** still runs the project's character lookup on its own.

## Ask a second question about the original book

Start the server with `tools/ilm --history` on the machine with the two installed histories. A successful lookup includes a drawing strip and the complete sheet. In the browser, **Ask about this page** opens the same sheet for discussion. In Python, pass the lookup as the second argument. Check the printed heading before interpreting a proposed answer.

```python
from ilm_client import Reader

reader = Reader()
entry = reader.ask("馬", mode="plates")
if entry.complete:
    print(entry.summary())
    answer = reader.ask("这一页引了哪本书？", entry, mode="discuss")
    print(answer.text, answer.summary()["page"])
```

You can also save the lookup with `entry.save("horse")` and use `tools/ilm-read --document horse --mode discuss '这一页引了哪本书？'` later. This works for a historical column or a printed dictionary entry with an original sheet. The client checks the original image in the folder. The server opens the cited edition locally, verifies the paper pixels and reads that sheet again without another search. The citation remains attached to the follow-up. A missing or changed edition stops the request.

## Limits

* Each server has one active conversation. Starting another question in the browser or in a different client replaces that conversation. Ask follow-ups within two minutes. Saved results exclude the continuation key.
* This is a local, single-user interface. The client sends files directly to the loopback address and checks every returned file against the response manifest. A local process able to impersonate the server can also supply its own manifest. Use a trusted workstation. Saved folders contain readable copies of the submitted material.
* A normal stop means the writer finished. It says nothing about correctness. Exit code 3 indicates an incomplete or unavailable answer. Code 2 indicates invalid input, connection failure or a response that could not be verified. Confirm the server is running if the first request fails. Close the foreground server with Ctrl+C.

## 中文

在本地启用书库和视觉编码器后，选择**整页问答**和一本书，在**查看**中选**比较前五页**。模型会对照问题逐页查看，再选一页作答。若内容不符，可以打开其他候选页，核对原文后指定页码提问。

用 `tools/ilm --cpu --receipts` 启动本地服务。选择“读取小票金额”后打开整张小票，或在另一个终端运行 `tools/ilm-read --mode receipt --document receipt.jpg --out reading`。模型会尝试读取小计、税额、总额、现金和找零。请逐项对照原图。问号表示没有选中位置，不能当作零。有时数字本身读对了，但选中的其实是折扣行而非税额行。

在项目根目录运行 `tools/ilm`，另开一个终端运行 `tools/ilm-read --list`。可以直接输入问题，也可以用 `--document` 给出截图、PDF 或保存的字形流。用 `--mode discuss` 阅读后，在两分钟内用 Python 的 `reader.follow(...)` 继续追问。只用 CPU 时，服务端加 `--cpu`，提问时指定页面并加 `--mode extract`。请对照原图核实人名、时间与数字。模型正常停止不代表答案正确。

查英文词源时，请先用 `tools/ilm-read --list` 查看已安装的词典。若结果为 `suggestions_only`，可以勾选「允许近似匹配」或使用 `--suggest` 查找候选词。形近词可能指向完全不同的词条，使用前请核对扫描页上的词头与年代标记。

查到历史字形或词典条目后，点击「就本页提问」，可以继续询问原书中的内容。也可以在 Python 中把结果作为 `reader.ask` 的第二个参数。程序会核验同一版书和同一页图像，并在回答中保留书名及页码。
