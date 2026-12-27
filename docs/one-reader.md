# One reader for questions, pictures and printed language

For a highlighted extract from a Chinese passage, the separate [quotation reader](quotation-reader.md) works on CPU and returns the original ink. Its experimental weights are local to the research workstation.

You can start with an empty desk. Type a question, paste text from a book or drop in a photograph. The reader can keep the positions of the marks, write an answer as pictures and read those pictures back. A saved EQG carries the actual glyphs, including drawings for which there is no Unicode character.

[Install](#run-locally) · [Use from Python](language.md) · [Make a course](teach-pages.md) · [中文](#使用方法)

## Run locally

On a Linux computer with a 24 GB NVIDIA GPU, install the [fonts and CUDA dependencies](language.md#start-on-one-gpu). The public reader includes an illustrated atlas. A separate download supplies the [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) language and vision backbone. One loaded copy handles all tabs.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git visual-language
cd visual-language
git show HEAD:ilm-workbench-files.txt | git sparse-checkout set --no-cone --stdin
git checkout main
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-volume.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.workbench
```

For a full checkout with the dependencies already installed, run just the last command. If you keep the backbone elsewhere, pass `--folder PATH`. When the address appears, open [the reading desk](http://127.0.0.1:8198/) in a browser on the same computer. This address belongs to the local server. Keep the process open while reading, then press Ctrl+C to release the card.

On the workstation with the local book collection, run `ilm-visual` in a terminal and open the address it prints. With no attachment, choose **Illustrate → Quote entry**. Try **请摘出「馬」的甲骨文原图和英文释义。** The reader uses the printed question to find an entry, then quotes the drawing and the English line as a single stream. You can save **EQG ↓** and reopen it. Check the heading and the highlighted rows. A missing heading gives an empty response here. You can still use **Send** for an ordinary question. This option needs the local [book collection and fitted writer](../evidence/stream-v1/field-alphabet/).

## Choose what to read

| Your question | What to do |
| --- | --- |
| How would I say this in Chinese? | Type the sentence and the request. Send it with the source empty. |
| What time is the last bus? | Attach a picture of the timetable. Try **Fine print** when the cells are small. |
| Where did the train stop? | Select **Paste text**, paste the passage and choose **Use as source**. Type the question and click **Find answer**. |
| How did a character change? | Choose **Illustrate** and ask about one character. Use the main send button for an explanation. |
| Which character did you just show me? | Select **Use as source** on the answer and ask about it. You can save the EQG for a different session. |

**Fine print** reads the page with the Ink adapter and allows 2,560 page positions. The usual limit is 896. **Find answer** prints the passage and question on the same sheet. These start fresh readings. Check the [number exchange test](../evidence/stream-v1/page-budget/) and [exam passages](../evidence/stream-v1/unseen-exams/) before relying on an extracted figure or phrase.

## Ask for specific drawings

Leave the source empty, choose **Illustrate**, type `请依次展示“馬”的甲骨文和金文原图，再用中文简短说明区别。` and click **Named forms**. This control quotes drawings only, even when the question also asks for prose. Use the result as a source for a follow-up question. Try reversing the two names.

[![A request for two forms of 馬 returns two source drawings](../evidence/stream-v1/named-drawings/browser/horse/screen.png)](../evidence/stream-v1/named-drawings/browser/readback/screen.png)

In the [first comparison](../evidence/stream-v1/named-drawings/) the reader completed both requested orders on 33 of 48 headings in Chinese and just 12 of 48 in English. Treat **Named forms** as experimental.

The language model chooses a character heading from the pictured question. A smaller reader learns the ordered names of the requested forms from the strokes of that question. It matches the captions on the opened plate and copies the pictured forms directly. It can return one to three distinct forms from the public atlas of 1,628 characters. The available periods vary by entry. It may decline when a name is unclear or a matching picture is missing. A confident reading can still pick the wrong character or order. The labels identify the source collection's categories. They do not independently date an inscription.

To inspect the sequence reader with a known heading, run the following from the repository root. Use an output directory that does not yet exist.

```bash
python -m equisymbol.named_forms --heading 馬 \
  --question '请依次展示“馬”的甲骨文和金文原图，再用中文简短说明区别。' --out horse
```

This version runs on the CPU and skips heading prediction. Omit `--heading 馬` for a complete reading with the backbone. The question can also come from `--image FILE`, `--glyphs FILE.eqg` or `--ids` with integer token IDs. Check `reply.json` for the heading, stop and selected rows. On success, compare `answer.png` and `answer.eqg` with `reference.png`. The [paired experiment](../evidence/stream-v1/named-drawings/) includes unavailable forms and missing labels.

## Open a book and apply a local course

```bash
python -m equisymbol.workbench --book pages.pdf --index book-index \
  --lessons private/course --layout
```

Use a PDF or a folder of page images. The book and course are independent. Omit `--lessons` if you have no [local course](teach-pages.md), or omit both book arguments to read single attachments. Keep the index and saved outputs private when the book or your questions are private. This is a loopback application for one computer. The [page stream guide](glyph-page.md) covers stored marks and their original positions.

[Check the two-tab session](../evidence/stream-v1/one-reader/). On an actual table the second question reused the first answer, 77, and the model wrote 七十七. In a separate exchange it answered two different passage questions with 西门. Only the second was correct. [Read the local course results](../evidence/stream-v1/local-lessons/) before deciding which reader to use.

## 使用方法

启动后，在本机浏览器打开终端显示的地址。直接打字就能提问，也可以粘贴一段文字、打开照片或载入 EQG 字形流。问表格中的数字时可选“读小字”。要从段落里找答案，将段落设为来源，再单独输入问题。保留原图，核对人名、数字和引文。

想查看一个字的古文字形时，清空附件，进入图解模式，按顺序写出想看的字形，点“按名取图”。这个按钮只返回图册中的字形，最多三张。把回答设为来源，就能对着原图追问。模型有时会读错字头或顺序，图册也有缺项。没有字符编码的图形依然可以随 EQG 保存和重读。

本机安装了词典和相应权重时，运行 `ilm-visual`，在图解模式中点“图文摘录”。试试“请摘出「馬」的甲骨文原图和英文释义。”模型会把原图和英文释义放在同一条字形流里。找不到词条时它会留空。要问普通问题，可以直接点“发送”。
