# Open a book in EquiSymbol

Ask a question with the keyboard. By default the reader sees a print of what you type. A photograph, a saved glyph stream or a sequence of token IDs can also be the question. Add a source only if you need one.

[Try the glyph workbench in a browser](https://lachlan.lazying.art/EquiSymbol/marks.html) · [An answer about 山](../evidence/stream-v1/open-library/browser/) · [A reply that becomes a new question](../evidence/stream-v1/visual-values/desk.md)

The browser workbench lets you inspect actual recordings and edit glyph streams. New language answers require the local model below.

## Install the reader

We tested Linux x86-64, Python 3.10, CUDA PyTorch and one 24 GB RTX 4090 D. Install the system fonts `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core`. The [checked short installation](../evidence/stream-v1/page-search/table.json) contains 499 files (383,806,753 bytes), including trained projections and the Commons drawing atlas. Setup links the pinned alphabet of the main checkpoint. The separate language and vision checkpoint is [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git reading-table
cd reading-table
git show HEAD:ilm-table-files.txt | git sparse-checkout set --no-cone --stdin
git checkout main
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-volume.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.reading_table
```

Omit `--download` if the checkpoint is already in the local cache. For an existing separate snapshot use `--folder PATH` on both Python commands in place of the download. Wait for the printed address. Open [the local reader](http://127.0.0.1:8198/) on that workstation. From another machine you can use `ssh -N -L 8198:127.0.0.1:8198 user@workstation`. The reader binds only to loopback. Ctrl+C stops the reader and releases the GPU. Stop one copy before starting another.

## Try a page

Compare [two readings of a library notice](../evidence/stream-v1/reading-table/) with one pair of doors exchanged. The page also includes a request supplied as text, a saved stream and a degraded picture.

- **Ask** a question in Chinese or English. For a printed question use the question attachment. For a page you want to ask about, attach it as the source. The camera proposes regions automatically. Select a few marks, change their order and ask about the new stream. The page itself remains available to the reader on a normal question.
- **Illustrate** a request such as “Show oracle bone and bronze forms of 山. What feature do they share?” The drawings come from the illustrated reference. The model chooses positions on its page and can write an explanation. Inspect the displayed page and the original cells. A correct shape does not guarantee an accurate label or explanation.
- Download the answer as an EQG file. Start a new conversation and attach that file as input. You can also open it in the glyph workbench. Cells can carry drawings without Unicode names. The text transcription alone cannot preserve those cells.
- **Adjust white space** changes only the gaps between strokes on a white page. **Restore original page** puts back the exact previous image and regions. Changing the layout starts a new reading. Keep the original if the reader loses track of the columns.

## Find a page from a question

```bash
python -m equisymbol.reading_table --book notes.pdf --index ./notes-index
```

Use a local PDF you trust or a folder of pictures or EQG files. The reader rasterises each page and packs each patch into eight bytes. The question is also a picture. Its patches vote for pages. In **Search & ask**, check the selected page and inspect the patch matches. A highlight explains a match used in the search. It does not establish the truth of the accompanying answer. For a difficult section, attach the relevant page yourself and ask a shorter question about one region.

Keep the index private. Its bytes depend on the book and the trained weights. Use a fresh directory if either changes. To keep the reply, source image and search trace together, the same model has a command-line interface.

```bash
python -m equisymbol.open_volume notes.pdf --index ./notes-index \
  --ask "What dates does the table cover?" --out ./first-reply
```

Use a fresh output directory. Check `source.png` beside `answer.png`. The complete packet is in `answer.eqg`. See [the paired retrieval study and the six PDF examples](../evidence/stream-v1/page-search/).

## Optional switches

| Option | Effect |
|---|---|
| `--layout` | Try a learned spacing decision for an uploaded picture of horizontal text. Each choice uses only that picture. An altered view is reversible, including a question attachment. Check the decision in the answer trace. |
| `--auto` | Let Original try a visual A/B decision about whether a new question needs the illustrated reference. It sees both orders. Turn off the switch to keep control of the mode. |
| `--compiled` | Reuse CUDA execution graphs for repeated writing. The extra memory and setup cost can outweigh the saving on short visits. |
| `--shelf` | Use separately licensed local dictionaries on a workstation that already holds the corresponding research assets. Those sources are absent from the public checkout. |

In a [printed Chinese comparison](../evidence/stream-v1/page-rhythm/), automatic spacing helped the reader answer more questions correctly in two different orders. The geometry detector missed many degraded grids, so use it as an option. Keep the original alongside the adjusted page.

The integrated reader shares one backbone. Learned visual readers and experimental decisions are selectable. It can repeat a wrong answer, mistake the writing direction, choose an unrelated page or quote a drawing at the wrong stage. Check the visible sources for important details.

## 中文

按上面的步骤启动后，在同一台电脑上打开终端显示的地址。直接输入中文即可提问。默认会把问题排成图像，模型读到的是这些字的形状。问题本身是一张图时，请把它添加到问题栏。书页、照片和需要查阅的材料放在左侧。模型会自动划分区域，也可以从中取出部分字形，重新排列后继续提问。

要看字形演变，选择 **Illustrate**，例如输入「请给出『山』的甲骨文和金文，并指出一处相同之处。」字形来自可核对的字形表，选哪一格以及怎样解释由模型决定。下载的 EQG 文件能保存没有文字编码的字形。将它放进新对话，就能继续看图提问。只复制纯文字会丢失这些字形。

用 `--book` 打开 PDF 后，模型按每页的图像查找答案。请对照它实际选中的页面。密排方格可试「调整字行间距」，效果不好时可以还原。`--layout` 会尝试从图片判断是否需要调整，`--auto` 会尝试判断是否需要查阅图文词典。这些功能仍在试验，复杂版面、古文字名称和解释都可能出错。
