# Read a page, return a glyph and read it again

[中文使用](#直接用中文提问) · [What the experiments measure](protocol.md) · [Source](../../../equisymbol/ilm_reader.py)

Type a question to start a conversation. A picture is optional. If you open one, the reader keeps both the original page and the locations of the marks it found. You can inspect the written answer, download its glyphs and open them as the source of a new question. An unfamiliar drawing can survive this round trip without ever receiving a character code.

## Local installation

The release targets Linux x86-64, Python 3.10, a CUDA installation of PyTorch and one 24 GB RTX 4090 D. Install the [system typefaces](../local-illustrations/usage.md) first. The following sparse checkout includes the released visual heads and the small atlas. The shared 8B model and the local typeface index are separate.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git visual-reader
cd visual-reader
git show HEAD:ilm-reader-files.txt | git sparse-checkout set --no-cone --stdin
git checkout
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.ilm_reader --serve
```

The setup command checks the [Qwen3-VL-8B-Instruct snapshot](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and links its verified alphabet. Omit `--download` when it is already cached. To reuse a snapshot elsewhere on disk, pass `--folder PATH` to both commands and leave out the download option.

Open [the local reader](http://127.0.0.1:8198/) on the same machine once the server prints the address. For an SSH workstation, run `ssh -N -L 8198:127.0.0.1:8198 user@workstation` locally, then open that address in a browser. The server uses loopback. Stop it with Ctrl+C before running a separate GPU process. The first load takes longer because the reader builds the alphabet.

## Three ways to answer

**Ask** a question in any wording. Typed questions are printed by default. A glyph file can also be the question itself. If exact readback is enabled, an unambiguous known string can use the language channel. Images still need the visual channel. For questions about a long document, the entire page and a cropped view may reveal different facts. Check the source resolution and region overlay before interpreting a wrong answer. The reader may omit lines, invent a detail or answer a different question.

**Illustrate** uses a small temporary set of picture addresses. With no page, try “Show the earliest and latest forms of 水 in the atlas. What difference can you see?” The writer first reads the question and writes an entry title. If it finds the entry it can mix ordinary glyphs and the original book drawings in its answer. With a supplied image it uses regions of that image. A numbered address is meaningful only on the displayed sheet. The model chooses what to return. The exact referenced pixels travel with the answer. The writer does not draw a hypothetical ancestor. A misplaced picture, a missing form and an unsupported historical explanation are separate errors.

**Locate** requires a page. Ask for one short answer, such as a name on a sign. The reader predicts a source location as well as a spelling. Compare them yourself. A correct word can accompany the wrong crop. Save the selection to ask about that crop directly.

Use the examples to fill in a question, then submit it. You can edit the wording first. The examples contain no stored replies. The default writer uses the original frozen backbone. The optional Ink, Gain, Plane and Tile updates share its weights. Ink is used for evidence. Illustration supports the original writer and Ink. The ordinary conversation can continue under any of the five writers. Changing writer prevents accidental use of another writer's attention history. Use a new chat for an independent answer.

## Files and commands

Each command takes a new output directory and loads the model once. The browser reuses one resident model. Try the same question, the same printed page and the same returned marks.

```bash
python -m equisymbol.ilm_reader --ask 'How much is 17 plus 28? Reply with the number only.' --out number
python -m equisymbol.ilm_reader --ask '请展示图册中最早和最晚的水字，比较一个能看到的差别。' --mode illustrate --out water
python -m equisymbol.ilm_reader --page water/answer.eqg --page-kind glyphs --ask 'Which forms are visible? Describe their shapes.' --out reread
python -m equisymbol.ilm_reader --page evidence/stream-v1/reading-desk/parcel-en-0.png --ask 'Which mark was placed on the parcel at dispatch?' --mode illustrate --out parcel
```

| Input | Format |
| --- | --- |
| Typed request | `--ask 'Your question'` |
| Token sequence | `--kind tokens --ask question.json` containing `{"vocabulary":"qwen","ids":[...]}` |
| Photograph of the request | `--kind image --ask question.png` |
| Original marks | `--kind glyphs --ask question.eqg` |
| Earlier positioned page | `--kind layout --ask folder` with `paper.png`, `positions.json` and `words.eqg` |
| Separate source | `--page image.jpg` or any of the same formats with `--page-kind` |

Open `reply.json` first. It records the method and the available files. If the reader wrote an answer, `answer.eqg` is the reusable visual stream. `answer.png` is a lossless page for human inspection. An illustration may produce a title without an answer if there is no matching page. Check the sheet, the text, numbered references and end condition. An object replacement character (U+FFFC) marks a drawing in text. Plain text alone loses the image. A reply that reached its limit may be incomplete. To try different weights for ordinary reading, add `--arm ink`, `--arm gain`, `--arm plane` or `--arm tile`.

The larger research collection of book scans, its optional column camera and the private English dictionary index are outside this installation. The public reader uses the supplied page detector and the released atlas. Use `--columns off` to run without the research camera. The `--shelf` option is for sites with the licensed local reference files.

## 直接用中文提问

按上面的步骤安装，在模型所在的电脑上运行 `python -m equisymbol.ilm_reader --serve`，等终端显示地址后打开[本地阅读器](http://127.0.0.1:8198/)。点击右上角的「中文」切换界面。可以直接打字，不用上传图片。默认情况下，问题会先被排成字形再交给模型阅读。

想看古文字，可以试试「请展示图册中最早和最晚的水字，比较一个能看到的差别。」使用「图文回答」模式，检查模型读出的条目、图版和回答里的原图。也可以上传书页，显示自动识别出的区域，再用自己的问题测试。文字解释有可能出错，图形也可能选错。对照原页才能判断引用是否准确。

下载 `answer.eqg` 后，可以把它作为下一次提问的材料。没有对应字符编码的图形也保存在里面。下载的 PNG 适合直接看，纯文本里的占位符不能还原原图。要看模型在图片的哪一处找到了答案，上传原图，切换到「定位答案」，核对选区与它写出的答案。
