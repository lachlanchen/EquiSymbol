# Leaf · 在原图上找答案

Read a short Chinese passage with a question. Type both fields or open a picture of either one. For a multiple-choice question, add each option on its own line. The reader points to a quotation or returns a printed alternative. Both decisions use one 85.8M checkpoint. You can inspect where the answer came from, save the selected strokes or give them back to the model.

[Original page](../evidence/stream-v1/united-reading/leaf/first.png) · [After one edit](../evidence/stream-v1/united-reading/leaf/edit.png) · [Enlargement error](../evidence/stream-v1/united-reading/leaf/camera.png) · [Options](../evidence/stream-v1/united-reading/leaf/choice.png) · [Mobile](../evidence/stream-v1/united-reading/leaf/mobile.png)

![The reader selects 四点 from the notice](../evidence/stream-v1/united-reading/leaf/first.png)

## Open on the research workstation

Run `ilm-leaf` and then open [the local desk](http://127.0.0.1:8199/). For English controls use [the English desk](http://127.0.0.1:8199/?lang=en). The server stays on this computer, uses a single CPU thread for inference and releases its port when you press Ctrl+C. If the [two-specialist desk](quotation-reader.md) is already open on 8199, choose a free port with `ilm-leaf --port 8200` and open the address it prints.

The command enables research mode for the [Transfer checkpoint](../evidence/stream-v1/united-reading/). The reader fell short of the qualification on exams. The checkpoint and the individual training records remain on the research workstation. Cloning the repository alone won't start this reader. The optical weights, source, [training protocol](../evidence/stream-v1/united-reading/protocol.md) and [example submissions and responses](../evidence/stream-v1/united-reading/leaf/outputs.zip) are public. For a reader that runs entirely in a browser, try the separate [illustrated character atlas](https://lachlan.lazying.art/EquiSymbol/eyes/). For free answers see [the GPU reader](one-reader.md).

## Ask the first question

```bash
python -m equisymbol.leaf --study \
  --passage '市图书馆周一闭馆。周二至周五，阅览室上午九点开放，下午六点关闭。周六和周日，阅览室上午十点开放，下午四点关闭。' \
  --ask '阅览室周末下午几点关闭？' --out weekend
```

On the original notice, asking about weekends yielded ![four](../evidence/stream-v1/united-reading/examples/original0-answer.png). Change the weekend closing time to 三点. The answer became ![three](../evidence/stream-v1/united-reading/examples/edit0-answer.png). When we enlarged the original by 1.5, it chose the weekday time ![six](../evidence/stream-v1/united-reading/examples/camera-answer.png). The same reader produced a spurious mark for all four unanswerable questions. It always selects a span if the layout admits one. **Check the highlighted evidence.**

Add two to six `--option` arguments to ask for one entire alternative. Pass `--passage-image file.png` or `--ask-image file.png` to mix pictures and words, `--passage-glyphs source.eqg` for a strip and `--ask-tokens '[…]'` with a JSON array of this project's native token IDs. A complete pictured form can be read alone when it follows the field layout used in the study. With no separate question, `--passage-glyphs sheet.eqs` opens a positioned multiple-choice sheet. Use a new output folder for each read. For a standard complete quotation form on CUDA add `--device cuda --execution direct`. The [timings](../evidence/stream-v1/rapid-reading/) exclude the web interface and startup.

```python
from pathlib import Path
from PIL import Image
from equisymbol.leaf import restore

reader = restore(study=True)
answer = reader.read(Image.open("page.png"), "阅览室周末下午几点关闭？")
answer.save(Path("enlarged"))
```

On a completed read, open `selection.png` beside `answer.png`. Each returned glyph in `answer.eqg` comes from one rectangle in `reading.json`. The visual stream can pass to another reader independently of Unicode. In the browser choose **Use this answer as the next passage**, then ask a fresh question. The packet preserves the selected pixels. Plain EQG does not store the page margins, original line breaks or spacing between crops. Reflow can change the next answer. Keep the original image or a positioned sheet to preserve layout.

The [41 original browser calls](../evidence/stream-v1/united-reading/desk.json) used four familiar notices and eight option questions. Both questions for each notice passed, three of four edits worked, and four of eight options were right in each order. On the first question, typed text, native token IDs, a print image and the original glyph stream agreed. On a separate short transit notice, reflowing the recovered source into a new line changed the returned packet. A broken tape was rejected before reading.

## Inspect a Chinese logic checkpoint

Run `ilm-logic` on the research workstation and open [the local comparison](http://127.0.0.1:8202/). It loads Cycle on the CPU. The reader shows the model name and weight fingerprint below the answer. Close it with Ctrl+C. To switch readers, run `ilm-logic --student mean --serve` or `ilm-logic --student labels --serve`. The ordinary `ilm-leaf` command retains Transfer.

Here is the first of [two authored examples](../evidence/stream-v1/reading-cycle/bridge.json). Change the last clause to 黄队比蓝队晚 and ask again. The correct first team changes from Yellow to Red. Compare the reader’s highlight with the words on each page.

```bash
python -m equisymbol.logic --study --student cycle --fixed \
  --passage '三支队伍依次过桥。红队比蓝队早，黄队比红队早。' \
  --ask '最先过桥的是哪支队伍？' \
  --option 红队 --option 蓝队 --option 黄队 --option 不能确定 \
  --out bridge-reading
```

Supply `--passage-image bridge-reading/source.png` or `--passage-glyphs bridge-reading/sheet.eqs` on its own to read the complete form again. Use a new output directory each time. The EQS sheet retains positions. The EQG answer carries just the chosen marks. [Results and limitations](../evidence/stream-v1/reading-cycle/) include the reader’s wrong answers. The research checkpoints stay private because the training data include noncommercial material. A public clone includes the code, sample outputs and aggregate evidence. Running the three students requires the private checkpoints.

## 在工作站上试用

在这台工作站运行 `ilm-logic`，打开[本机推理页面](http://127.0.0.1:8202/)，可以试用新训练的 Cycle。输入短文、问题和备选答案，或直接打开整页图片。它会圈出自己选择的原文。请核对选项和字形。这个研究模型可能会选错，即使找不到依据也可能照样作答。按 Ctrl+C 关闭。

在终端运行 `ilm-leaf`，等它显示地址，再打开[本机页面](http://127.0.0.1:8199/)。原文和问题都可以直接打字，也可以分别打开图片。点“添加选项”，每行写一个候选答案。程序会标出它实际选中的位置。想接着问，可以把这段字形作为下一次的原文。用完在终端按 Ctrl+C 关闭。

这是实验版。请看高亮位置是否真的回答了问题。上面的例子里，同一张通知放大后，模型把周末的闭馆时间读成了工作日的时间。即使原文没有答案，它也可能会挑出一段文字。需要自由问答或查看字形演变时，在这台工作站上使用 `ilm-visual`。
