# Ask about a diagram in English or Chinese

[Run locally](#run-locally) · [中文](#读图和写字) · [Drawings and credits](sources/) · [All 16 questions](questions.json) · [All replies](examples/) · [Code](../../../equisymbol/read_visually.py)

**What word in the legend labels the blue curve?** The model reads the printed question and the drawing, writes *sin* and exports the [three marks](examples/01/first.eqg). Those marks can become the next page. With only the reply as input, the reader answered *sin* when asked “What word is shown?”

[![The reader answers from the sine and cosine graph by Geek3](browser/01-first.png)](examples/01/)

The graph is [Geek3’s illustration](https://commons.wikimedia.org/wiki/File:Mplwp_sin_cos_piaxis.svg), CC BY 3.0, shown here inside the reader. See the [water](browser/05-first.png), [spectrum](browser/09-first.png), [cell](browser/13-first.png), [choice](browser/01-crossed.png) and [page-free](browser/ordinary.png) views. The water figure by [Eurico Zimbres](https://commons.wikimedia.org/wiki/File:Water_phase_diagram.svg) and its adaptation in this example are CC BY-SA 2.5.

## Run locally

Use Linux, a 24 GB CUDA GPU, Python 3.10 and Pillow with RAQM. Install the Noto and HanaMin [fonts and dependencies](../shared-reader/#start-with-a-short-checkout). The first download needs about 50 GiB of free cache space. For an existing snapshot pass `--folder /path/to/snapshot` in place of `--download` and to the reader. The reader uses Qwen3-VL-8B-Instruct with the project’s glyph channel and visual models. The 395-file installation measured 261.2 MB plus the 17.55 GB backbone and software dependencies. The demonstration drawings are additional files.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git diagrams
cd diagrams
rev=1aa9a8086be80511076280a442c5ea16b954f00b
{ git show "$rev:survey-reader-files.txt"; echo '/evidence/stream-v1/survey-reader/sources/'; } | git sparse-checkout set --no-cone --stdin
git checkout --detach "$rev"
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.read_visually --device 0 --serve
```

Open [the local reader](http://127.0.0.1:8198/) on that computer when the address appears. From another computer use SSH port forwarding. End the server with Ctrl+C before running the shell examples below. Use a new folder for each answer.

```sh
pages=evidence/stream-v1/survey-reader/sources
python -m equisymbol.read_visually --text 'How many minutes are in two hours?' --out time
python -m equisymbol.read_visually --short first --page "$pages/sine.png" \
  --text 'What word in the legend labels the blue curve?' --out legend
python -m equisymbol.read_visually --short first --page legend/answer.eqg \
  --text 'What word is shown?' --out again
python -m equisymbol.read_visually --short detail --page "$pages/plant.png" \
  --text '左侧的两个绿色英文标题中，位置偏下的是哪个单词？' --out cell
```

Replace `--text` with `--image`, `--tokens` or `--glyphs` for a pictured question, a native token record or an EQG stream. The page can be an image, a glyph packet, an exported page directory, or text supplied with `--page-text`. Each answer includes `answer.png` and `answer.eqg`. For an ordinary dialogue question, `--spell` also allows access to exact spelling. For four alternatives use `--choose crossed` with four ordered `--option` or `--option-file` arguments. A choice returns the addressed option. A short answer is written by the model before it sees any choices in this experiment.

## Where a second reading helps

We chose these 16 questions after inspecting the four drawings and [fixed them before inference](protocol.md). Each drawing has two questions in each language. Spelling is compared after normalisation, including case folding. The English questions all passed both intact free readings. On Chinese questions a closer look corrected one of two errors.

| Returned response | All correct | Median warm time |
|---|---:|---:|
| Free, up to 512 source sites | 14/16 | 231 ms |
| Free, up to 2,048 sites | 15/16 | 673 ms |
| Free, 512 sites on a different drawing | 1/16 | 222 ms |
| One arrangement of four choices | 14/16 | 326 ms |
| Four conventional arrangements | 15/16 | 750 ms |
| Four crossed arrangements | 15/16 | 745 ms |

The [fixed run](fixed.json) restored the model in 59.95 s on one RTX 4090 D. Peak allocated GPU memory reached 18.98 GB. Warm times exclude model loading and file verification. The same question returned identical answer pixels and stopping behaviour on the first example via typing, tokens, a glyph stream, a picture and a reopened layout. An ordinary two-hour calculation returned the same marks before and after page reading. The [browser check](display.json) matched all 22 responses and verified 66 downloads. In five cases a screenshot had replaced a same-named answer file in the capture folder. The verifier used a byte-identical repeat from the same case with the recorded digest. The [screens](browser/) and reply images are stored separately here.

These are interface examples. Their small size, deliberate choice and possible exposure during pretraining limit the inference. Read the [larger diagram comparison](../diagram-coupling/), the [answer record](result.json) and the [answer key](targets.json) separately.

## 读图和写字

打开本机网页，可以直接打字提问，也可以把照片或上一轮导出的字形流当作新的一页。读图时，模型先看问题的字形，再看图。生成的回答可以保存成图片或 EQG 文件。把这个文件交给下一次阅读时，无须先把它转录成文字。

[植物细胞图](sources/plant.png)左侧有两个绿色的英文标签。问“左侧的两个绿色英文标题中，位置偏下的是哪个单词？”时，第一次读错了，放大后才答对。下面是模型实际写出的字形。

| 第一次 | 增加图像细节后 |
|---|---|
| ![Chloroplast](examples/14/first.png) | ![Vacuole](examples/14/detail.png) |

另一道题问[蓝色曲线](sources/sine.png)在图中有几个最低点。正确答案是 2，两次都写成了 [4](examples/04/detail.png)。能读出图例，仍可能数错曲线的极小值。这里的 16 道题由研究者编写，主要用来检查读图、写字和重新输入能否连起来工作。
