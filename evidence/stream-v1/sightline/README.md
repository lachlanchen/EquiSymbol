# Sightline · Ask a question in print

[中文操作](#直接输入或读一张图片) · [The eleven conversations and checks](desk.json) · [Questions fixed before the run](plan.md) · [Reader](../../../equisymbol/sightline.py) · [Chromium test](../../../research/sightline/desk.py)

Type a question. The **Read visually** switch prints it for the visual encoder. You can also drop in a photograph, open a question as a glyph stream or paste a passage beside it. Source pages are optional. The reply appears as marks. Save those marks, change one, or use the reply as the page for a new question.

[![The reader uses a calendar notice and a photographed question. It answers Tuesday.](examples/calendar.png)](examples/calendar/)

This conversation used two images. [Question](examples/calendar/question.png) · [Page](examples/calendar/page.png) · [Original reply](examples/calendar/answer.png) · [Editable answer](examples/calendar/answer.eqg)

## One change to a page

| First reading | After replacing one glyph |
|---|---|
| [![8 ohms and 5 ohms. The answer is B.](examples/eight.png)](examples/eight.png) | [![3 ohms and 5 ohms. The new answer is A.](examples/three.png)](examples/three.png) |

The question stayed fixed. The source had 37 marks. We changed the 8 at position 13 to 3 and kept the other 36 marks. Editing the source cleared the model's history. The earlier reply on the right is visible to the person using the browser. It did not enter the next prediction.

## Read a research page

[Open the original page](article.png) · [Answer with subtraction](examples/table.png) · [Follow-up](examples/signs.png) · [Reopened page](examples/restored.png)

The reader saw all of page 69 of a [fixed edition of the paper](https://github.com/lachlanchen/EquiSymbol/blob/6b863944044e051bb1c68c1aa9e4d7f9e6745113/paper/glyph-stream/nature.pdf#page=69). The source was a raster with 2,508 visual positions. We printed the question separately. The reader found both counts for Chinese drawing requests and wrote **77 − 53 = 24**. It then gave **56** for the number of wrongly diverted signs. We downloaded the editable page, opened it in a new chat and obtained 56 again in short document mode. That last mode reads a losslessly decodable question through the language alphabet and the page as an image.

The first answer took 5.90 s for 180 decisions. The next question reused 3,098 positions from the conversation and took 0.92 s for three decisions. Different answer lengths preclude a speed comparison.

## What the model gets wrong

| A printed question | The same question through the alphabet |
|---|---|
| [![The visual route finds two 木 in 林](examples/wood.png)](examples/wood-mobile.png) | [![The language route incorrectly says three](examples/alphabet.png)](examples/alphabet.png) |

The visual answer described the two side-by-side 木 in 林. The alphabet route counted three. This single comparison cannot establish which route is generally better.

The [ice reply](examples/ice.png) correctly attributes floating to lower density but incorrectly attributes the change to expansion of individual water molecules. The open lattice spaces the molecules farther apart. See [USGS, Water Density](https://www.usgs.gov/water-science-school/science/water-density). The [Chinese follow-up](examples/translate.png) changes the explanation. When we [opened the first answer as glyphs](examples/reuse.png) and asked for a substance, the reader wrote “Water”.

## Run locally

Use Linux with Python 3.10, a CUDA-capable build of PyTorch and the fonts in `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core` on Debian. Pillow needs RAQM. From an existing checkout use the repository root. For the small checkout alone, these commands select 262 files totalling 26,318,805 bytes at the recorded revision. Git metadata and the Python environment are additional.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git visual-reader
cd visual-reader
rev=e5c0148f6537ffa59b2d22868b09770d73298bf7
git show "$rev:sightline-files.txt" | git sparse-checkout set --no-cone --stdin
git checkout --detach "$rev"
```

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.sightline_room --device 0
```

Open [127.0.0.1 on port 8198](http://127.0.0.1:8198/) on the same workstation after the address appears. For a remote workstation, forward port 8198 over SSH. Stop the server with Ctrl+C before launching another reader on that GPU.

The installer checks the [pinned snapshot](../reading-field/source.json), 17,545,914,364 bytes in addition to the checkout. Allow about 50 GiB free on the cache volume for the download and reserve. For an existing snapshot, replace `--download` with `--folder /path/to/snapshot` and pass the same folder to the reader. The installer links the verified vocabulary into the shared glyph channel if it is missing. The 8B route requires no 2B model download. Run `python -m equisymbol.setup_sightline --check` to verify the installation.

To read the paper from the terminal, use a new output directory. The input image is included in the small checkout.

```bash
python -m equisymbol.sightline --sight --view full2560 \
  --page evidence/stream-v1/sightline/article.png \
  --text 'How many more Chinese drawing requests did Action get right than Convolution? Show the subtraction.' \
  --limit 192 --out my-reading
```

`answer.eqg` contains the returned stream. `answer.png` shows its marks. `reply.json` records the route, prompt length, decisions, boundaries and file hashes. Use `--page my-reading/answer.eqg` with a new question, or use `--glyphs` in place of `--text` to supply a question as a stream.

The [installation check](install.json) ran this command in an isolated 262-file directory with an existing snapshot. The input raster, printed question, complete reply, glyph stream and reply image matched the live browser run exactly. On this workstation, setup took 27.0 seconds and the fresh command took 34.0 seconds, including model loading. The same Python environment and cached model were available to both runs. The [four short questions](table-answers.md) use this page in document mode.

## Scope of this run

The [original Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) contributes 8,767,123,696 parameters. The project supplies automatic page segmentation with a 4,044,182-parameter optical model, editable marks, retained page positions, exact alphabet readback and the visual feedback path. The language model scores its existing vocabulary. At every decision the reader commits the corresponding path of glyphs and a boundary. It recovers the next input address from that path. The downloaded stream and the display can be checked separately. A person can insert unnamed ink. The vocabulary still limits the marks this decoder generates unaided.

The browser ran 11 turns in Chromium on one RTX 4090 D. All 320 decisions, including stops, were checked against the live marks before feedback. Fresh, uncached decoding reproduced all 11 answers. The browser and direct Python request agreed on the calendar. No answer was substituted. These tests check the interface and model behaviour on chosen examples. They do not give an accuracy estimate. One host core and zero swap were used. Model preparation took 44.67 s, browser exercise and replays 46.78 s, peak CUDA allocation 18.72 GiB. The whole-board counter increased 11,981 J across preparation, browser use and replays combined.

## 直接输入或读一张图片

启动本地网页后，点右上角的 **中文**。可以直接打字，或选择 **打开问题或字形流**。勾选 **按图像阅读问题**，模型就会看到排印后的问题。还可以把照片放到 **原稿**，保留版面和每个字形的位置。

试着粘贴两行原稿，第一行写“电阻 A 为 8 欧姆”，第二行写“电阻 B 为 5 欧姆”。问“哪个电阻更小？只回答字母。”把 8 改为 3，再问一次。上方截图保留的是实际运行的英文例子。修改原稿会清除模型的对话记忆，屏幕上仍能看到前一次答案。可以下载答案的字形流，再把它作为下一次阅读的原稿。

[查看手机上的中文回答](examples/wood-mobile.png) · [查看同一问题的错误回答](examples/alphabet.png) · [查看原始输入和输出](examples/)
