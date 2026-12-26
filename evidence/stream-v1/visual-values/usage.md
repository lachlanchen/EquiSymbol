# Read what the model wrote

Start with a question in English or Chinese. No picture is required. By default the reader sees a print of your question. It writes a stream of visible marks and reads each chosen group of marks back before continuing. You can also use an image, a saved glyph packet or a sequence of known token IDs as the question.

## One GPU

The research release uses Linux x86-64, Python 3.10, a CUDA build of PyTorch and one 24 GB RTX 4090 D. Install the system fonts `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core`. The short checkout contains the visual heads, book of forms, code and file list. The shared [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) checkpoint is separate.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git local-ink
cd local-ink
git show HEAD:ilm-memory-files.txt | git sparse-checkout set --no-cone --stdin
git checkout main
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.ilm_memory --serve
```

If the weights are already cached, omit `--download`. For a separate local snapshot, use `--folder PATH` on both commands and omit `--download`. Wait for the local address. On the same workstation open [the reader](http://127.0.0.1:8198/). From another machine, forward that loopback port with `ssh -N -L 8198:127.0.0.1:8198 user@workstation`. The local reader takes a single GPU lease. Close it with Ctrl+C before using a separate model command.

## Three ways to return to an answer

1. **Follow up** keeps the earlier page, question, answer and visual attention history. For example, ask “Two trains leave at 09:15 and 09:43. How many minutes apart? Give only the number.” Then ask “If the later train is delayed by ten minutes, how many minutes apart now? Give just the number.” A cap or a writer change can prevent a continuation.
2. **Read as image** sends the printed answer to the camera. The ink is all it gets. Try asking for a name in the picture. Optical grouping can fail even when the original answers were legible.
3. **Ask about these drawings** appears when an illustrated answer contains referenced drawings. The reader keeps the drawings in the order returned and drops the words. Ask about visible differences. The next answer begins with the very same drawings followed by the model's own text. It receives no caption, entry name or date for them. Retaining the pixels guarantees neither the choice of drawing nor the explanation.

To try an illustration, select **Illustrate** with no page and type “Show the earliest and latest forms of 水 in the atlas. What difference can you see?” The [public atlas](https://lachlan.lazying.art/EquiSymbol/forms.html) contains modern redrawings. Check the linked originals. A difference in strokes alone cannot establish descent.

## Work with individual marks

On an answer, choose **Use as source**, then **Open glyphs**. You can also open the glyphs of an image you supplied. Automatic crops may contain several letters or part of a character. Select cells in any order, including repeats. **Use as new source** replaces the page with just those cells. **Save EQG** downloads the selection so that you can reopen it as a question or a page. A picture can survive even when the alphabet has no name for it. Check the picture when a text transcript contains the object replacement symbol.

The portable download includes the public atlas. On a workstation with an authorised, installed book index and camera, start the server with `--shelf` to look up entries in the local reference collection. An illustrated answer can draw an authentic form from the wrong entry. Use its selected title and the numbered reference page to check.

```bash
python -m equisymbol.ilm_memory --mode illustrate --ask 'Show two different old forms of 山.' --out mountain
```

When the model opens a reference it saves the actual page in `reference.png`. When it includes 1 to 64 pictures in the answer it also saves just those pictures, in output order, in `drawings.eqg`. With the local model running, you can ask a new question about those glyphs in the browser. Stop the server before running the command above.

## Save and verify

An `.eqg` file carries the physical marks. The page image and its cuts file are another lossless representation. Save both in one folder, without editing either file. You can verify an exact round trip without model inference.

```bash
python -m equisymbol.space_glyphs --sheet folder --out recovered.eqg
cmp answer.eqg recovered.eqg
```

For new model answers choose fresh result directories. The first call takes text. The second takes the actual sheet from the first, without the cuts or the text. The third takes an ordered glyph selection from the browser. The fourth takes the whole earlier answer as an anonymous glyph source.

```bash
python -m equisymbol.ilm_memory --arm line --ask 'Why is the sky blue? Write two sentences.' --out sky
python -m equisymbol.ilm_memory --page sky/sheet.png --ask 'What colour is named in this image?' --out colour
python -m equisymbol.ilm_memory --arm observe --page-kind glyphs --page drawings.eqg --ask '请简短地描述你看到的笔画。' --limit 128 --out shapes
python -m equisymbol.ilm_memory --page-kind glyphs --page sky/answer.eqg --ask '请用中文概括这一段。' --out summary
```

The first writer here is an experimental length forecast. **Line** chooses whether to apply Plane at the end of the prompt. Follow-ups keep the same choice. **Level** and **Detail** change the attention values at visual positions. Detail first subtracts their average within each picture. A question typed directly about a picture still has a picture in its context. Exact text readback (`--readback`) without a picture leaves these two updates inactive. Neither the source nor a dictionary answer is supplied to them as hidden text. Their scores and limitations are reported [here](README.md).

## 中文操作

不必上传图片。模型默认把输入的问题印出来再读。选择 **Illustrate**，输入「请给我看图册里『水』字最早和最晚的两种字形，并说明笔画有什么变化。」模型先选择字头，随后在回答中引用原图。字头、时代、解释都有可能出错，请核对图册和来源。

**追问字形**只保留回答中选出的字形，顺序不变。可以直接问「你能看出哪些笔画不同？」新回答会先给出这组原图，再写说明。**按图片重读**则把整页回答当成一张新照片送进模型。前一次对话的文字不会随图片传入。若想让模型记住原对话，请使用同一模型继续追问。

先点回答底部的**作为输入**，再点**查看字形**，就能按自己的顺序选字、重复选字或反转字形。选择**用作新材料**后，再输入下一问。可以上传照片，也可以全程只打字。

把排版图片和裁切记录放进同一个文件夹，就能用上面的命令恢复字形流，并与原来的 `answer.eqg` 逐字节比较。图片经过截图或重新压缩后不能保证完全恢复。
