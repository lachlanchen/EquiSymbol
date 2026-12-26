# One reader for words, pictures and saved marks

A question can be typed. A photograph can supply a page to read or the question itself. The answer contains an ordered stream of glyphs. A drawing may have no character code, so keep the stream to show it again.

[Use the browser instead](glyph-page.md) · [Inspect recorded replies](https://lachlan.lazying.art/EquiSymbol/marks.html) · [中文](#中文)

## Start on one GPU

The tested installation uses Linux x86-64, Python 3.10, CUDA PyTorch and one 24 GB RTX 4090 D. Install the system fonts `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core`. This checkout includes the trained EquiSymbol readers, the public atlas and the web interface. The final command downloads the separate [Qwen3-VL-8B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), which supplies the large vision and language backbone.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git visual-language
cd visual-language
git show HEAD:ilm-language-files.txt | git sparse-checkout set --no-cone --stdin
git checkout main
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-volume.txt
python -m equisymbol.setup_sightline --download
```

In a complete checkout on a machine with the checkpoint already cached, omit `--download`. To reuse an existing snapshot directory, pass `--folder PATH` to setup and `folder=PATH` to `open_model`. Run one copy at a time. Use a fresh Python process and open the reader before any other CUDA operation. Answer generation runs locally.

## Write and read back

```python
from pathlib import Path
from equisymbol.language import open_model

with open_model() as reader:
    reply = reader.ask("将这句英文译成中文，只写译文：The last bus leaves at 8:40 p.m. on Friday.")
    print(reply.text, reply.stop)
    reply.save("translation")
    if reply.eqg:
        again = reader.ask("What time does the bus leave?", page=reply)
        print(again.text, again.stop)

    drawing = reader.ask(
        "请依次展示“馬”的甲骨文和金文原图，再用中文简短说明区别。",
        reference=True, limit=128,
    )
    drawing.save("history")
    if drawing.png:
        print(Path("history/answer.png").resolve())
    if "drawings.eqg" in drawing.files:
        print(reader.ask("Which animal is shown?", page=drawing.files["drawings.eqg"]).text)
```

Choose new output directories on each run. The second question sees the marks in the answer. It cannot read the earlier conversation. Giving it only the drawings removes the explanatory words too. A model can select the right picture yet misidentify the period or invent a detail about it. Check the visible source and order of the drawings. The public atlas supplies modern copies of historical forms. The large research library of scanned books is separate.

## Read a page from disk

```python
from pathlib import Path
from equisymbol.language import Source, open_model, Pieces
from radial.ilm.tokens import vocabulary

with open_model() as reader:
    page = reader.see(Path("report.png"))
    page.save("paper")
    new_page = Source.open("paper")
    assert new_page == page
    question = "What is the largest number in the last column?"
    ids = Pieces.native(vocabulary().encode(question))
    assert reader.see(ids) == reader.see(question)
    answer = reader.ask(ids, page=new_page, arm="ink", limit=64)
    print(answer.text, answer.stop)
    answer.save("reading")
```

Use `Path` for files. An ordinary string is text, even if it contains a slash. Replace the filename and question with your own. A saved question, a previous `answer.eqg`, an image in bytes, a Pillow image, and a `Source` all work in either input position. For Qwen3-VL **content** IDs use `Pieces.partner(ids)`. Supply a complete UTF-8 sequence. A bare list would leave the vocabulary ambiguous.

- `reader.see` runs the learned region detector on a photograph. It puts the proposed groups of ink in reading order and retains the other strokes in small positioned pieces. A group can contain more than one letter. The reader checks recovery of the decoded RGB page before answering. Camera sampling after this check can still lose fine print.
- `reader.ask` starts a fresh reading. `arm="original"` uses the base reader. `arm="ink"` applies a fitted visual language update useful for short answers grounded in a page. `arm="plane"` uses the smaller rotation update. The [reading comparison](../evidence/stream-v1/reading-rotation/) includes the cost of the shared backbone. None of these settings wins every task.
- `reference=True` opens the illustrated atlas. `reference="auto"` lets the model decide between the atlas and a direct reply. Both require the original reader and a question without an attachment. A missed lookup may return no stream.
- The default page budget is 896 visual positions. For small print try `budget=1280` or `budget=2560` with an attached page and the original, Ink or Plane reader. A larger grid takes more memory. `limit` caps output at 1–512 decisions. Check the actual stop before trusting a truncated answer.
- `answer.eqg` contains the marks. `answer.png` is their display. `answer.text` uses U+FFFC for unidentified pictures. `answer.ids` is absent when the full reply lacks a native token representation. `answer.report` gives the recorded run details and hashes. The saved directory also contains the inputs. Treat it as private when the source is private.

## Inspect the intermediate representation

Reopen a saved page on CPU. The detector has already done its work. This experiment limits blank space while preserving the order of every row and column containing ink. The inverse restores the decoded RGB page. The scale bounds describe geometry alone.

```python
from equisymbol.language import Source

page = Source.open("paper")
print(len(page.glyphs), page.image.size)
small, inverse, scale = page.fit(budget=896)
assert inverse.recover(small).tobytes() == page.image.tobytes()
print(scale["original"], scale["achieved"], scale["ceiling"])
small.save("alternative-layout.png")
```

The model reads this layout only if you supply it explicitly as a new page. See [editing individual marks](glyph-page.md) for removing or replacing a proposed region. Compare readings after changing one mark, then check what else the answer changed.

## 中文

可以只输入文字。要读照片、截图或扫描页时，把图片作为 `page` 传入。问题本身也可以是一张图。`reader.see` 会自动定位字形区域，连框外的笔画也保留。`page.save` 保存字形与位置，`Source.open` 能在没有原图文件时重建页面。

普通问答用 `reader.ask("你的问题")`。查古文字可用 `reference=True`，让模型自行判断是否查图册可用 `reference="auto"`。回答中的图形未必对应现成的字符编码，保存 `answer.eqg` 才能保留它们的笔画和顺序。把返回值作为下一次的 `page`，模型会重新阅读上一次写下的字形。它不会继承上一轮隐藏的文字记录。核对出处、年代和解释时请查看实际返回的图。
