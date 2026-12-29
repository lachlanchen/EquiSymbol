# Reading desk

Ask a short question about a notice, a photographed page or a book. For a time, price or room number, compare the written reply with the **original print** before using it. The desk can point to the wrong line and still give a fluent answer.

## On the research workstation

Use one of these commands at a time. Run the model locally in the foreground. The trained page weights and licensed books stay on the workstation.

```bash
ilm-page --check
ilm-page
```

Open [the desk](http://127.0.0.1:8269/) in a browser on that computer while the command is running. The reader works on CPU and returns original marks. Press Ctrl+C to close it. To write new replies or ask a question without a document, start the desk with the local Qwen3-VL-8B writer on GPU 0.

```bash
ilm-page --writer
```

Use `ilm-page --shelf` for the writer and the additional local illustrated catalogue. A busy GPU, an occupied port or a mismatch in the trained weights stops startup. The launcher is [tools/ilm-page](../tools/ilm-page). The public checkout contains the programs and experiment records. Running this version also requires the private model installation, its pinned font and the workstation Python environment.

## Read a notice

1. Choose **PDF, image or glyphs** and drop in the whole image. You can also choose **Text** and paste a document. The reader will lay out its marks.
2. Ask a short question, preferably in the language of the page. For an event announcement, try “What time does the workshop start?” or “字形设计课几点开始？” You can supply a question image or a saved EQG instead.
3. Use **Source marks** to inspect which parts of the page the small model selected. The highlighted positions can be far apart. The spelling beside them is an optical estimate. Use **Full page** to have the writer read the document. **Compare views** reads both the entire page and an enlargement of selected regions. The two readings share the same writer, so agreement alone is weak evidence.
4. Check the page and the output. In particular, verify digits, decimal points, units, missing words and the name beside each number. Change the question to ask about a different entry. Each question starts a fresh reading.

With **No document**, choose **Ask directly** to ask for a translation or explanation. **Illustrated entry** looks for an entry and can return historical forms as images. The drawings come from a reference collection. Check the period and identity against the original source. Open the [atlas](https://lachlan.lazying.art/EquiSymbol/eyes/) for a smaller standalone illustration tool.

## Read a book

Choose a trusted PDF. The first question can take several minutes while the reader renders the pages and builds an index of visual marks. It uses the image on each page, including on a PDF with a hidden text layer. The search selects one page, with page 1 denoting the first PDF sheet. A printed page number can differ. The selected page can be wrong, especially for paraphrases and scripts the small model rarely saw. A book answer comes from one candidate page at a time.

For a second question use the optional two-minute memory setting in the browser. For repeated work on a large PDF, keep a private index using the command line. A changed book or reader requires a matching index. Treat this file, the input and any exported marks as sensitive.

```bash
umask 077
python -m equisymbol.document_eye --page-file book.pdf \
  --book-index book.eqbook --question 'Where does the word appear?' \
  --out first-reading
```

The command writes a fresh directory. Use the same PDF and index with another question and a different output directory. For a single source image use `--page-file notice.png` without an index. For native IDs use `--question-ids` followed by EquiSymbol IDs. IDs from a different tokenizer can denote unrelated marks. For the writer, add `--writer --mode wide` on a free GPU in the workstation CUDA environment.

## Read the same marks from Python

```python
from pathlib import Path
from equisymbol.document_eye.session import open_reader

with open_reader() as reader:
    page = reader.page(Path("notice.png"))
    one = reader.ask("字形设计课几点开始？", page=page)
    one.save(Path("time"))
    two = reader.ask("谁教字形设计课？", page=page)
    two.save(Path("teacher"))
    saved = reader.page(Path("time/source.eqg"))
    again = reader.ask(Path("time/question.eqg"), page=saved)
    print(again.record["evidence"]["readback"])
```

Pass paths as `Path` objects. A Python string is a question or a document. A list of integers denotes native token IDs. A saved EQG carries the actual cells. Reopening the cells preserves the strokes but changes the layout of a photograph. A second reading can therefore change the answer.

| File in a page result | What to inspect |
| --- | --- |
| `selection.png` | Regions selected by the compact reader before any written reply |
| `source.eqg`, `question.eqg` | Ordered input cells when the reader found marks |
| `answer.eqg`, `answer.png` | Original selected cells in page order, when any were selected |
| `wide-written.eqg`, `wide-written.png` | The writer's own answer in full-page mode |
| `wide-matches.png`, `wide-marks.eqg` | Possible original locations for individual marks after writing, when supported |
| `reading.json` | Page order, coordinates, stops, clipping, alignment details and file digests as applicable |

A matching letter can occur in many sentences. Treat the matches as a way to find the source and check it. They do not verify the meaning of a sentence. An empty selection, clipped input or unfinished answer deserves particular attention.

The compact reader learned from Chinese search pages. Keep a document question within 96 marks. Photographs are limited to 32 MiB, 64 megapixels and 32,768 pixels per side. The reader retains at most 8,192 detected marks per page. A PDF can have up to 2,048 pages and 256 MiB, with a separate limit of 8,388,608 positions including breaks. Use the original image for glyphs that cannot be typeset. Keep the local service on loopback and use trusted files.

## 中文快速使用

在装有模型的工作站运行 `ilm-page`，然后在该机器上打开 [阅读台](http://127.0.0.1:8269/)，点右上角切换语言。可以直接输入文字，也可以放入一张完整的图片、一份 PDF 或保存的字形流。先试“摘取原文”，看模型在原页上选中了哪些笔画。要生成答案，可以先按 Ctrl+C 结束当前服务，再运行 `ilm-page --writer`。没有资料也能直接提问。查询古文字图例时，可以运行 `ilm-page --shelf` 使用本机书库。

查书时请核对 PDF 页序和印刷页码。模型可能选错页，也可能把同一行的数字抄错。字形流可以保留没有对应字符编码的原图，重新排版后再读，答案可能改变。涉及时间、金额、单位或人名时，请回到原页确认。
