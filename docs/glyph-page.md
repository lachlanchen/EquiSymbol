# What does the reader see?

Ask in the language you normally use. You can type a question with no attachment. To read a page, attach it once. The model finds groups of marks automatically and keeps their positions. Parts of the page outside those groups travel in small unlabelled pictures. This lets a drawing, a seal or a symbol with no character code survive a missed detection.

[Explore a recording](https://lachlan.lazying.art/EquiSymbol/marks.html) · [Open the saved pages and readings](../evidence/stream-v1/glyph-page/examples/) · [How page recovery works](../evidence/stream-v1/glyph-page/theory.md)

## Open the local model

Use the Linux, font, CUDA and Python prerequisites in [the reading table instructions](reading-table.md#install-the-reader). For a new checkout use the expanded file list.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git ink-pages
cd ink-pages
git show HEAD:ilm-marks-files.txt | git sparse-checkout set --no-cone --stdin
git checkout main
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-volume.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.glyph_table
```

In a full checkout with the checkpoint installed, run just the last line. Use the loopback address printed by the program on the same computer. Stop the server with Ctrl+C when finished. The [installed files](../evidence/stream-v1/glyph-page/install.json) include the word detector. The 8B vision and language checkpoint is a separate download. Generating answers requires that checkpoint. One 24 GB RTX 4090 D ran the full reader.

## Inspect a page

1. Attach a photo, ask a question and expand the layer controls. **All ink** retains the complete page. **Inside boxes** shows the regions selected by the learned detector at their original positions. **Outside boxes** removes those regions. **Reflow boxes** puts detected regions in sequence.
2. Select a view and ask the same question. Switching views starts a fresh reading. This changes the pixels that reach the reader. A correct answer from a partial view can still be a guess.
3. Return to **All ink**, save the source, clear the tab and attach the saved JSON. It contains the geometry and the EQG packets in base64. You can keep the result even if the machine interpreting the marks has no font for them. A saved view contains only what you selected. Keep original photos as well.
4. Download the answer and use its EQG file as the next question or source. Typed questions, the native token vocabulary, printed questions and glyph files all work in the same tab. A glyph carries its own pixels. An unknown drawing need never be turned into an invented Unicode character.

## Work with packets directly

```bash
python -m equisymbol.glyph_page pack notice.png --out marks
python -m equisymbol.glyph_page render marks --out page.png
python -m equisymbol.glyph_page render marks --view remainder --out missed.png
python -m equisymbol.glyph_page ask marks --question 'Which entrance should I use on Saturday?' --out answer
```

Each output path must be new. The command line writes the binary geometry and individual glyph packets into a directory. The browser bundles the same format in one JSON file. For an edit, `python -m equisymbol.glyph_page edit marks --index 0 --erase --out reduced` clears the first detected box. Use `--mark another.png` instead of `--erase` to replace it. Work from the printed list of proposal coordinates. The operation cannot recover covered strokes, and the new reading is a separate experiment.

## 中文

在当前电脑打开终端显示的地址。可以直接键入问题。附加图片后，模型自动找出字形区域，记录位置，框外留下的笔画也会单独保存。切换“框内”“框外”“重排框内字形”会实际改变模型下一次读到的图像。若要保存整页，请先选“全部”。清空当前阅读后，可重新导入保存的 JSON 文件。回答也能保存为 EQG 文件，再作为问题或材料输入。能保存古文字的笔画，不等于能准确判断它的时代或含义。
