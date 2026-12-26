# Read a page and write in glyphs

**[Open the glyph viewer](https://lachlan.lazying.art/EquiSymbol/marks.html)** · [Run the visual writer](evidence/stream-v1/reading-edition/usage.md) · [中文使用](evidence/stream-v1/reading-edition/usage.md#直接用中文提问) · [What it gets right and wrong](evidence/stream-v1/reading-edition/)

Type a question or give the reader a picture, a glyph stream or token IDs. This [answer about 水](evidence/stream-v1/reading-edition/desk.md) contains two original historical forms. Collect the drawings in the browser, change their order and save the result as input to the model. The browser can edit 19 recorded answers offline. New inference runs locally on one GPU.

[![A real answer with oracle-bone and seal drawings from the atlas](evidence/stream-v1/reading-edition/samples/water.png)](https://lachlan.lazying.art/EquiSymbol/marks.html)

[Install the reading desk](evidence/stream-v1/reading-desk/usage.md) for typed, pictured or glyph questions. Save a reply as glyphs, quote a mark, retrieve forms of a character or switch between a follow-up and an independent question about the same page. [See the browser examples and mistakes.](evidence/stream-v1/reading-desk/)
[Try the 81,920-coefficient update](models/glyph-stream/reading-gain/) · [Compare every illustrated and bilingual reply](evidence/stream-v1/reading-gain/gallery.md)

**[One 24 GB GPU and an 8B visual language model](evidence/stream-v1/shared-reader/)** · [Continue training on a local collection](evidence/stream-v1/visual-lessons/) · [Browser examples](evidence/stream-v1/sightline/) · [Smaller 2B reader](#installation)

The 8B guide covers the conversation window, a whole research page, a scene photograph and selection among four printed or illustrated alternatives. Both sizes accept the same stored marks. Each uses its own verified checkpoint and local server.

## A character atlas on CPU

**[Ask for a historical drawing on CPU](evidence/stream-v1/unavailable-forms/#run-locally)** · [中文使用](evidence/stream-v1/unavailable-forms/#中文使用) · [Original glyph](evidence/stream-v1/unavailable-forms/browser/returned-1180.png) · [Title error](evidence/stream-v1/unavailable-forms/browser/misread-1180.png)

请给我看“濼”的甲骨文。 The 3.10M reader sees this as a picture, opens the entry and returns the oracle bone drawing as both pixels and a glyph stream. A second question can request a picture missing from the book. The reader checks the missing captions too. On a separate structured [dictionary comparison](evidence/stream-v1/visual-quotation/), it answered **433 of 512** requests against 356 for a general writer with the same book. It quotes one field and cannot explain an origin in prose.

## The smaller reader

[中文指南](#直接输入问题) · [Examples with saved answers](https://github.com/lachlanchen/EquiSymbol/tree/main/evidence/stream-v1/follow-ink/examples) · [Model and evaluation](https://github.com/lachlanchen/EquiSymbol/tree/main/models/glyph-stream/follow-ink)

Open the reader, type a question and press **Send**. No image is required. To try a reading task, choose **Type a page**, enter the first line below and ask the question on the second line. Swap the two numbers on the page and ask again.

> Leave the blue cases at gate 12. Move the green cases to gate 37.
>
> Which gate is for the green cases?

A photograph works in the same place. **Add page** keeps the picture beside the question. **Insert picture** places it at the cursor. After a reply, use **Pick glyphs** to reuse just a few marks in another question. Choose the source, click one mark or the two ends of a run, and press **Insert into question**. A marked drawing can travel without a Unicode name.

## Installation

Linux with Python 3.10 and one RTX 4090 D is the tested configuration. On Debian, install the fonts from `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core`. Use Pillow with RAQM. Start inside the EquiSymbol checkout and use a fresh environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_reader --download
python -m equisymbol.setup_reader --check
python -m equisymbol.reading --device 0 --model page --replay
```

Open [127.0.0.1:8193](http://127.0.0.1:8193/) on the same machine. The server listens only on loopback. For a remote machine, forward its port 8193 over SSH. Stop the server with Ctrl+C before starting another reader process. CPU operation uses `--device cpu` without `--replay`.

For an existing [Qwen3-VL-2B-Instruct snapshot](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203), use `--folder /path/to/snapshot` in place of `--download`. The installer checks and links 11 files (4.27 GB). Keep that folder. For an installation already linked here, start with `--check`. Inference runs offline. Text and images remain local.

## Save an answer and read it again

Use new output directories for each run.

```bash
python -m equisymbol.reading --device 0 --model page --replay \
  --page-text 'Leave the blue cases at gate 12. Move the green cases to gate 37.' \
  --text 'Which gate is for the green cases?' --limit 64 --out gate
python -m equisymbol.reading --device 0 --model page --replay \
  --text 'Which number is shown?' --page gate/answer.eqg --out reread
```

The first command writes `answer.png` for viewing, `answer.eqg` for reuse, `decisions.eqg` for the earlier writing steps and `reply.json` for the route, stopping reason and file hashes. Use `--page sheet.jpg` for a photographed page. To read a saved positioned page use the exported page directory. A flat EQG preserves the selected marks alone.

| Input within the question, in order | Command option |
| --- | --- |
| Type a question or part of one | `--text 'What does this mean?'` |
| Photograph or diagram | `--image sign.png` |
| Saved marks | `--glyphs gate/answer.eqg` |
| Encoded text | `--tokens text.json` with `{"vocabulary":"native","ids":[...]}` or vocabulary `qwen` |

## Work directly with the stream

```python
from equisymbol.reading import open_reader

with open_reader(model="page", device="0", replay=True) as reader:
    answer = reader.read("Which gate is for the green cases?",
                         page="Leave the blue cases at gate 12. Move the green cases to gate 37.")
    print(answer.text, answer.complete)
    answer.save("first-turn")
    if len(answer.glyphs.ink):
        first = answer.take(0, 1)
        next_turn = reader.read("Read this mark ", first)
        next_turn.save("one-mark")
```

`open_reader()` opens the public edition. Until this release its Python default required a private update, now available explicitly as `model="predict"` in the training checkout. Each `read` call starts independently. Supply image bytes directly or inspect `reader.ingest(image_bytes, page=True)`. Use `answer.take(start, stop, field="page")` on the corresponding response to select marks by index, counting from zero and excluding the stop index. On large scans the reader saves the sampled view. During the live turn, `page-source` can select original pixels. Keep the scan if you need those pixels later. The single-image Python input accepts still images up to 32 MiB, 48 megapixels and 16,384 pixels per side. Inline pictures share a smaller budget.

## Let the camera choose a view

For a question printed on a single picture, try `--print-mode choice` with `--model page`. The camera measures the print and chooses the photo, its proposed glyph reading or both. The same image can still be reopened and edited. This option is experimental. It leaves the question alone when you attach a separate page, use `--sight` or continue a previous turn. The default shows the photo with its layout. See the [transfer comparison](https://github.com/lachlanchen/EquiSymbol/tree/main/evidence/stream-v1/print-transfer).

## What to expect

The public [backbone](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) supplies general language and vision. EquiSymbol adds the line reader, an editable glyph stream and a short-answer update trained on typeset images of English and Chinese paragraphs. The update operates when there is a separate page. For freer writing with a page, try `--model public` to omit it.

A photographed page keeps the original layout in the visual input. The automatic cuts can span more than one character. A spelling proposed by the eye can be wrong. With ordinary typed input the reader can recover the corresponding model embeddings from its marks. Choose `--sight` for a visual rendering of the whole question. At output, tied language scores select visible paths through an alphabet. Reading the selected marks back supplies the next step. This limits what the writer can draw on its own. A user can still bring an unfamiliar symbol into the conversation by selecting its pixels. Attention indicates where one learned component looked. Check important readings against the page.

## 直接输入问题

打开[本机阅读室](http://127.0.0.1:8193/)，点右上角的 **中文**。可以直接提问，无须上传图片。想试试读一段文字，可以点 **输入书页**，把下面第一行放在书页里，第二行放在问题框里。

> 值班表：周一在南门，周二在东门。
>
> 周二在哪里值班？

把书页里的南门和东门对调，再问一次。也可以点 **附上书页**，让模型读整张照片。要问一个键盘打不出来的字，点 **取字形**，选取原图里的字形或回答中的一段，再点 **插入问题**。这一步传入的是图形。你还可以保存 `answer.eqg`，下次把它当作新的问题或书页。

首次使用请按[安装步骤](#installation)准备 Python、字体和模型。在工作站上打开终端，进入项目目录，确认环境已激活，再启动本地服务。

```bash
python -m equisymbol.reading --device 0 --model page --replay
```

如果浏览器和服务在两台电脑上，在浏览器所在的电脑执行 `ssh -N -L 8193:127.0.0.1:8193 用户名@工作站`，把最后一项换成你的 SSH 登录地址，再打开上面的本机链接。停止服务请在运行模型的终端按 Ctrl+C。

如果问题本身印在照片上，可以在启动命令末尾加上 `--print-mode choice`，尝试让模型在原图、识读出的字形流和两者合用之间自动选择。默认保留原图布局。

模型用千问的语言和视觉主干，另有字形识别层和经过训练的书页短答层。启用短答层时，另附书页会让模型更倾向于抄出简短答案。只输入问题也能使用。模型可能认错字、漏读或选错位置，核对时请查看原页。放入问题的生僻字可以保留原笔画，模型自己书写时仍受输出字表限制。
