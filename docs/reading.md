# Ask a page, then check the print

For one printed or typed paragraph, [open EquiSymbol Read](https://lachlan.lazying.art/EquiSymbol/read.html). Ask a question in English or Chinese and check the selected glyphs against the page. [Offline version, Python and 中文说明](read.md).

For the full set of tools on the training workstation start with **EquiSymbol Visual Reader**. Paste a passage, a picture of a page or an earlier answer. Type a question or add a picture of it. The reader returns marks you can inspect and use in another question. No upload to an external service is needed.

| I want to… | Launch | What reads the question |
| --- | --- | --- |
| Inspect a page without asking anything | [`equisymbol --start transcribe`](glyphs.md#read-a-page-before-asking-a-question) | Native line and glyph readers |
| Ask a question, check the quotation or reopen a paragraph PNG | [`equisymbol`](glyphs.md) | Native readers on the CPU |
| Recheck uncertain characters on a horizontal Chinese page | [`equisymbol --start glance`](../evidence/stream-v1/local-glance/) | Experimental line and character readers on the CPU |
| Teach the reader to quote a passage from examples | [`tools/ilm-course`](quotation.md) | Private training and CPU reading |
| Ask one question across two English pages | [`equisymbol --start across`](glyphs.md#ask-one-question-across-two-english-pages) | Experimental CPU reader that passes its first answer into the next question |
| Follow an answer across two selected English pages | [`ilm-follow`](glyphs.md#follow-an-english-quotation-with-the-adapted-reader) | Native two-page reader on the CPU |
| Take one English paragraph offline in a single file | `ilm-open --lines` | Native Lines inside the browser |
| Search local books, inspect a receipt or switch between documents | `ilm-open` | Native tools and an optional local Qwen3-VL reader |
| Write or translate a message | [`ilm-daily`](daily.md) | Local Qwen3-VL for chat, native Lines for a short English reading |

Start one at a time. Leave the terminal open for a local service and press **Ctrl+C** to stop it. The offline file runs until you close its tab.

[Follow an answer across two pages](https://lachlan.lazying.art/EquiSymbol/reading/link.html?lang=en) · [逐字核对两页之间的传递](https://lachlan.lazying.art/EquiSymbol/reading/link.html?lang=zh) · [Inspect two historical forms](https://lachlan.lazying.art/EquiSymbol/reading/link.html?case=forms)

The replay includes every question and miss. Choose **Image input** to see the three original pictures. Switch to **Typed input** for the words. Use the arrows under **Compare one glyph** to check a cell against its place in the second question. [Run it with your own files](glyphs-cli.md#carry-the-original-marks-to-a-new-page).

On a different computer, the [public glyph viewer](https://lachlan.lazying.art/EquiSymbol/marks.html) can open the answer files below. [Reverse two historical drawings](../evidence/stream-v1/reopened-answers/) or [compare the tests and their limits](../evidence/stream-v1/). The viewer works on stored results and your own marks. To ask a new question, use a trained reader.

## Inspect the input and reuse a reply

```bash
ilm-link
```

Select **Load example** and choose **Read and answer**. Under **Inspect marks**, compare the returned answer to the passage that supplied it. Choose **Use as passage** to read the answer again, or download **Answer** as **EQG**. The saved stream can cross from the browser to [another program](glyphs-cli.md). You can keep a drawing even when it has no spelling.

Use **Insert into question** to put an answer between new words. The next page receives the actual marks you chose. [Ask a question about an eclipse](../evidence/stream-v1/question-desk/) and reuse the reply, even after closing the browser.

* **English & Chinese · Read or calculate a number** can choose different operations on the same page. [Try three pictured questions](../evidence/stream-v1/return-value/desk/), inspect the operands and load the answer as another page.
* **Chinese · Read both sides of a mark** [compares two views](../evidence/stream-v1/two-sided-ink/desk/) of the same print. The original shapes are always available.
* **Chinese · Printed styles** uses neighbouring marks when the print is hard to read. [Ask two questions from pictures](../evidence/stream-v1/reading-chain/desk/). Compare the proposed reading with the source. Most answers failed on the more difficult fonts.
* **English & Chinese · Answer or calculate** uses one bilingual reader. Try [the paired example](../evidence/stream-v1/retained-answers/#a-worked-example-in-two-languages). Inspect the selected numbers and operation. The model can choose the wrong part of the picture. A decimal calculator executes its choice.
* **English · Screenshots** can use both the original cuts and a proposed reading. Choose **Keep both views** to save an EQR. Open [a saved page](../evidence/stream-v1/paired-stream/example/page.eqr) with [the first](../evidence/stream-v1/paired-stream/example/first.eqr) or [second question](../evidence/stream-v1/paired-stream/example/second.eqr). Check what the model read against [the original picture](../evidence/stream-v1/visual-desk/camera/page.png). You need the original for page coordinates. An EQR gives you both glyph layers on a new sheet.

[Inspect an actual reading](https://lachlan.lazying.art/EquiSymbol/reading/camera.html) · [Follow a calculation](https://lachlan.lazying.art/EquiSymbol/reading/calculation.html) · [Application and limitations](glyphs.md)

These linked pages show completed readings. Open the installed app to ask a new question.

## One English passage

```bash
ilm-open --lines
```

Paste the passage and type a question. For printed material, choose the picture in either field, or use a picture for both. Start with a clear, horizontal, single-column passage. **Original print** shows what the camera received. Compare **Passage as read** and **Question as read** before using the answer. Save its picture for a person or the EQG file for another reader.

This file contains the line camera and the trained answer network. A browser executes both without a server. No question goes to a cloud model. The pictures and the private weights stay on the workstation. [Offline results](../evidence/stream-v1/portable-lines/) include the limits of this edition.

## A longer conversation

```bash
ilm-open
```

Leave the terminal open. Wait for the browser to appear. With a browser already open, use `ilm-open --url-only` to start the desk and print the address. The service binds to [this workstation](http://127.0.0.1:8269/) while it is running. The same address on a phone points to the phone itself. Press **Ctrl+C** in the launching terminal to finish.

* **English** · Choose **Ask about a passage**. Paste a page, ask a short question and keep that page for a follow-up. A proposed supporting passage is a second prediction. For a yes or no answer, read it and decide whether it actually supports the reply.
* **Chinese** · Choose **Read a whole passage** to look for a quotation. Keep the original printed marks when a name has an unusual character. For the history of a character, use the illustrated dictionary option. A copied form comes from a particular entry. A written account is a separate model output.
* **Receipts** · Choose **Read receipt amounts**. Compare the result with the selected line. A percentage, a discount and a tax can have similar neighbours. See [the actual substitution](receipts.md).
* **Photo, poster or document** · Attach the picture or paste a screenshot. Choose **Whole image** for a short answer or **Selected areas** to inspect the regions the reader chose. Both use Qwen3-VL-8B. **Chat** can give a longer explanation. Compare small type, signs and amounts with the picture. The [160 original questions](../evidence/stream-v1/observed-pages/) include both successes and wrong answers.
* **Open questions** · The conversation writer uses a local Qwen3-VL companion. For a short factual request with typed or encoded input, try **Short answer**. [The comparison](../evidence/stream-v1/answer-briefly/) measures whole answers in three language versions. Extra explanation, a correct spelling and a supported fact are different properties.

Save the conversation for review before closing the session. Saved HTML and glyph packets can contain information from the original page. Keep them private when the source is private.

Use `ilm-open --native` for the English network alone. Add `--cpu` to avoid taking a GPU. The CPU desk has fewer tools. Use one foreground service at a time. The launcher will not redirect an occupied port, stop an existing reader or start a background training job.

## A file another program can read

A single command on the workstation can read a stored page without an HTTP service. In the project directory, try two questions from the [example](../evidence/stream-v1/marked-evidence/example/). Choose a new destination folder.

```bash
src=evidence/stream-v1/marked-evidence/example
ilm-study --network cited --page "$src/page.eqg" \
    --read "$src/001/question.eqg" --ask "How many company keys were there?" \
    --out second-reading
```

Open `second-reading/index.html` to read the results. Find the proposed location and action for each turn in `read.json`. Compare `002/source.png` with `002/answer.png`. The files `002/source.eqg` and `002/answer.eqg` preserve the two streams. When a supporting passage is available, `002/page-support.png` shows the proposed region.

In [the stored reading](../evidence/stream-v1/marked-evidence/example/), the reader marked [the phrase around the company count](../evidence/stream-v1/marked-evidence/example/002/page-support.png) and returned [51](../evidence/stream-v1/marked-evidence/example/002/answer.png). Download [the two glyphs](../evidence/stream-v1/marked-evidence/example/002/answer.eqg) and open them in Visual Reader to inspect the strokes.

The command also accepts a typed `--passage`, a page image, UTF-8 text, saved EQG or EQP, or a JSON array of native token identifiers. Supply questions in order with `--ask` or `--read`. Keep the page within 4,096 marks and each question within 256. A single short request leaves more room for the page.

## What makes the quotation visual?

The compact models take marks and positions. The line camera proposes a reading but preserves the original cut. The text input layer draws known glyphs. Another program can supply the intermediate packet directly. The model chooses where to start and stop, or in some readers a small learned answer. Its response carries images first. A string or a sequence of identifiers can be recovered where the marks have known readings. Coordinates tell you what to inspect. They cannot establish that the proposed answer is true.

[Programmatic access](ilm-client.md) · [Book search](document-reader.md) · [Story reader](story-reader.md) · [Local commands](local-readers.md)

## Installation boundary

The commands here describe a configured Linux workstation with trained weights and source books. A source clone does not include private data or the complete fitted models. On this workstation `tools/equisymbol` launches the same reader as the menu. It runs only while the terminal is open. Check the shortcut with `python tools/visual_menu.py`. The `--restore` option returns the reader entry to its previous version and keeps the terminal command. `--upgrade` verifies the browser and command results before switching the shortcut back. Other applications retain their original entries.

## 在工作站上使用

运行 `equisymbol` 或打开 **EquiSymbol 字形阅读器**。想先看看模型读出了什么，可以选择「只读字形」。输入文字、图片或以前保存的字形流，点击任一字形就能查看原图中对应的位置。用「双层字形 · EQR」保存原图切片和模型读法，再把这个文件作为原文提问。回答引用的字形可以和原始切片逐个核对。字形文件保留笔画，原始版面还需要原图。[查看中英文实测](../evidence/stream-v1/reading-room/)

没有安装模型时，可以在[字形查看器](https://lachlan.lazying.art/EquiSymbol/marks.html)里[重排「樊」的两幅原图](../evidence/stream-v1/reopened-answers/)。查看器可以打开和保存字形文件。要提出新问题，请使用训练好的阅读器。

在应用菜单打开 **EquiSymbol 字形阅读器**，粘贴文字、图片或添加保存的字形文件。原文和问题都可以用图片。查看答案时可以逐字核对原图，选择「用作原文」能把回答直接交还给模型。可以用[同一篇中英文短文](../evidence/stream-v1/retained-answers/#a-worked-example-in-two-languages)检查模型怎样选数、选运算和引用原文。中文里，数字后面的量词和题目的要求会影响答案。

在命令行运行 `ilm-link` 也能打开这个阅读器。答完第一题，选择「插入新问题」，在原字形前后补上文字，再选「设为问题」。换一页原文，提交新问题。也可以先「保存 EQG」，下次直接打开。[用日食和月食试一下](../evidence/stream-v1/question-desk/)。遇到中文印刷体，可以试「中文 · 结合前后字形」。遇到人名或数字时要对照原图。

如果两页都是英文，也可以先关闭原来的阅读器，再运行 `ilm-follow`。这个版本经过了跨页问答训练。请提供两页资料和两步问题，先核对第一次返回的字形，再把它放进下一题。[查看实际结果](../evidence/stream-v1/retained-actions/)。

离线阅读英文短文时，在应用菜单打开 **EquiSymbol Lines**。可以直接粘贴文字，也可以把段落和问题分别作为图片交给模型。回答后请对照原图检查文字。保存的 EQG 文件可以重新输入模型。

连续追问、查字形或读书时，打开 **EquiSymbol Reading Desk**。等浏览器打开后，在「阅读追问」里读英文段落，或用「整段查读」查找中文原文。粘贴图片时，可以直接选「整图简答」，也可以用「选区简答」查看阅读范围。这两项由本机 Qwen3-VL-8B 协助回答。字形来自书中的具体条目。模型写出的说明需要另行核实。使用完毕后，在启动阅读台的终端按 **Ctrl+C**。
