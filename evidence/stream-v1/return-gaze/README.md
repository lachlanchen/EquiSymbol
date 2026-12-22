# Ask a question and see where the reader looked

[Install on one GPU](#install-on-one-gpu) · [中文操作](#中文操作) · [Why look twice?](../glyph-reentry/) · [CPU reader](../word-binding/)

Which exit letter is shown for Li Yuen Street (East & West)? On this Hong Kong directory the model wrote **C**. The first region showed **B**. Comparing the actual written marks with the sign led it back to **C**.

[![A letter and two crops from the English station question](examples/en-C-cards.png)](examples/en-C.png)

The model can make a change in the wrong direction. For Pedder Street it wrote **D** and found D at first, then returned a [crop of K](examples/en-D.png). For the Chinese question about Chater House the [written answer itself is wrong](examples/zh-E.png). Both crops remain available. The second look can change the evidence, never the spelling.

## Install on one GPU

Use Linux, the [typefaces](../local-illustrations/usage.md), Python 3.10 and a 24 GB GPU. Download the shared model once. If it is installed, omit `--download`. The server binds to loopback. Open the printed address on the same computer.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git desk
cd desk
git show HEAD:visual-desk-files.txt | git sparse-checkout set --no-cone --stdin
git checkout
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.visual_desk --device 0
```

1. Open a blank conversation and type a question. No upload is required. See a [plain question and response](examples/words.png).
2. Choose **Station guide**. The sample supplies the photo and a question about Statue Square. Choose **Read print** to run it. Try replacing the question with the one above. **Ask** uses the ordinary conversational reader. **Read print** is for a short printed answer and its possible location.
3. Select **Compare on the original**. Orange identifies the first selection and turquoise the second. The brighter area is a separate estimate of a wider region. Each crop is an unaltered part of the photo. **Save glyphs** keeps the pixels in an editable packet. **Open crop** makes that picture the input of a new reading. [First and second Mercer Street crops](examples/mercer.png) · [A new question about the second crop](examples/again.png).
4. To locate a word you already know, open the [Mercer Street photograph](../printed-address/sources/mercer.jpg) and enter MERCER. Choose **Find word**. Only the small visual networks perform this search. [Direct search](examples/search.png) always chooses a candidate, even if the word is missing.
5. End the local server with Ctrl+C. The [conversation guide](../reading-desk/usage.md) explains editing, historical forms, follow-up questions and the difference between a text request and a visual one.

### 中文操作

按上面的步骤安装，在同一台电脑上打开终端显示的地址，切换为中文。可以直接提问，也可以选择「地铁出口」，输入「前往利源東／西街的出口是哪個英文字母？」再按「看图找字」。[查看手机宽度下的实际结果](examples/zh-C.png)。

「书写结果」是模型写出的字形。「初次定位」和「回看原图」都直接保留照片中的像素。点「打开原图」可以把其中一块作为下一轮的输入。已知字词时，可在提问栏输入它，再选「找同形字」。即使目标并不存在，系统也可能选中一块图。用于地名、地址和金额时请核对原图。

## What runs locally

One [Qwen3-VL-8B](../shared-reader/) checkpoint serves ordinary dialogue and the Ink adaptation. For **Read print**, the photographed page and the pictured question pass through the adapted language reader once. The area and word heads share that observation. The [detector and matching network](../glyph-reentry/method.md) use the outgoing answer as pixels alongside the original location distribution. The browser can send the extracted pixels back without a name. [Read the implementation](../../../equisymbol/visual_desk.py).

The checkout contained 386 files and 261.1 MB of project files, excluding the shared foundation weights and dependencies. The tested configuration contained 8,809,708,819 parameters. On one RTX 4090 D, peak allocated GPU memory was 18.14 GB. Loading took 50.54 s after imports and setup. The following 108.19 s included Chromium, model calls, repeated downloads and screenshots. [Timing and hashes](browser.json) · [Offline replay](../../../research/return_gaze/browser.py)

The [browser check](browser.json) ran on an offline checkout without archived replies or the station answer key. It opened the six [specified](protocol.md) requests on two photographs and repeated one request using an exported glyph stream. An independent process compared 44 downloaded files with the two earlier runs. It also checked the prediction masks, coordinates and exact pixels of the selected crop after re-entry. The fresh ordinary reply to the text-only question was Tokyo. Reopening the extracted word gave MERCER. On the Chinese question for E, the writer still returned J.

A first verification reached the final question-packet comparison and asked for a file the original locator had never exported. The [earlier desk](../coupled-reading/examples/question.eqg) holds that exact packet. Checking it there reproduced the first browser result. We repeated the full visit with this address and a revised mobile layout. The test closed its server and checked that the port was released. The interactions illustrate behaviour on known pictures. They add no new accuracy observations to the [1,584-question experiment](../glyph-reentry/).

The Central station photograph (FAIWOODAS Shaumi, August 2022) and its crops and overlays are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The Mercer Street photograph (Garblesohong, October 2012) and corresponding adaptations are under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the [original file addresses, credits and terms](../printed-address/examples.md). These pictures do not provide current travel directions.
