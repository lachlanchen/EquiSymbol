# A reading desk for words and pictures

Type a question, open a photograph or reuse glyphs from an earlier answer. Both the source page and the question may contain pictures. You can leave the source empty. **Ask** produces a stream of marks and an exact transcription where available. Other controls select drawings from a source or show you which part of a photograph may support the answer.

## Install

The full reader runs locally on a 24 GB NVIDIA GPU. The examples use Linux, Python 3.10, the system fonts in the [illustrated reader instructions](../local-illustrations/usage.md) and a verified Qwen3-VL-8B-Instruct snapshot. The first run builds an index from the installed typefaces. Keep the index and snapshot for later readings.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git visual-desk
cd visual-desk
git show HEAD:reading-desk-files.txt | git sparse-checkout set --no-cone --stdin
git checkout
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.reading_desk --device 0
```

If the verified snapshot is already in the reader's cache, omit `--download`. If you keep it elsewhere, use `--folder PATH` with both Python commands in place of the download option. Open [the desk on the same computer](http://127.0.0.1:8198/). To use an SSH workstation, run `ssh -N -L 8198:127.0.0.1:8198 user@workstation` locally. Use the same address in your local browser. The service listens on loopback. Quit with Ctrl+C to release memory. It can keep two browser tabs and expires inactive sessions when a later visitor connects. One model serves the tabs in turn.

## Read and check

1. Choose **Two tables** and press **Ask**. The first reading opens the page. To ask which row supported the reply, open Settings and turn off document mode. Select **Follow up** and ask “Which row gave that count?” For a fresh question about the same page, clear the follow-up switch. The inspector records the size of the page and any reused positions. A fresh reading should reuse only the page.
2. Choose **New chat**, then **A photograph**. **Ask** lets the model generate an answer. **Show area** gives a separate short answer with an estimated region. The agreement check shows how different readings of the same picture answer. Agreement and a plausible region can both accompany a mistake.
3. Choose **Historical forms** and use **Find forms**. An optical reader selects a heading. The illustrated reader consults the [Wikimedia Commons edition](../../../docs/forms.html) and reads the stage labels. The displayed sequence contains sourced drawings. Check the heading, dates and credits against the originals. An ordering of examples does not establish a lineage.
4. Choose **Parcel marks**. **Quote a mark** temporarily labels possible drawings on a working copy, then takes the selected rectangle from the unaltered image. The choice can fail even when the copied ink is exact. Try the [Chinese and English versions](pages.md) and exchange the drawing positions.
5. Use **Read as source** on a set of drawings. Ask what differs between two of them. The new page contains just those marks. To save a lossless reply, use **Save glyphs**. Reopen the `.eqg` file as a question or a source. A PNG is a flat visual preview. Use the packet to retain separate marks.

**Read visually** renders typed questions before the visual encoder sees them. Uncheck it for the ordinary spelling path when exact recovery is possible. **Open a question** accepts a single picture, a glyph stream or a token packet. A JSON packet has a `vocabulary` field equal to `native` or `qwen`, and an `ids` array of content IDs. All token bytes together must form valid UTF-8. The interface converts them into glyphs. A mark supplied as pixels can have no Unicode counterpart and stay visible in a saved packet. The general writer generates from a finite action vocabulary. The page and book controls can additionally return unfamiliar pictures from their sources.

## 直接用中文提问

不必上传图片。打开阅读台后，点右上角「中文」。可以打字，也可以把图片或字形流作为原稿。用图片提问时，选择打开问题。勾选「按图像阅读问题」会把输入的文字先排成图像。答复可以保存成字形流，再当作新的问题或原稿。

查字形时可以输入「请从早到晚展示水字的历代字形」，选择「查字形演变」。图形取自有出处的图版，读者可以核对字头、顺序与出处。若要从一份运单里找出某个未编码的图章，可以打开[中文运单](parcel-zh-0.png)，输入「发货时在包裹上盖了哪个图章？」，选择「摘录图形」。返回的是原图中的一块。请对照原稿核实是否选对。
