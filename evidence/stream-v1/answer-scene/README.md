# Read the writing on a photograph

[English desktop](browser/screen-en-A.png) · [中文窄屏界面](browser/screen-zh-A.png) · [Question with no photograph](browser/screen-ordinary.png) · [Installation](#install) · [中文使用方法](#中文使用方法)

**Which exit letter is shown for Connaught Road Central?** The reader writes a short answer. A second visual network sees this writing and uses the first network's spatial predictions to return a piece of the original photograph. These are two distinct glyph streams. Click an image to download its glyphs.

| Question | Issued answer | Original crop |
| --- | --- | --- |
| [Connaught Road Central](browser/screen-en-A.png) | [![Written A](examples/en-A/answer.png)](examples/en-A/answer.eqg) | [![The original A](examples/en-A/evidence.png)](examples/en-A/evidence.eqg) |
| [First English word on the white sign](browser/screen-mercer.png) | [![Written MERCER](examples/mercer/answer.png)](examples/mercer/answer.eqg) | [![STREET, an incorrect location](examples/mercer/evidence.png)](examples/mercer/evidence.eqg) |
| [Code in the blue square](browser/screen-whitty.png) | [![Written B1](examples/whitty/answer.png)](examples/whitty/answer.eqg) | [![Only the B](examples/whitty/evidence.png)](examples/whitty/evidence.eqg) |

These are the first three public questions, with the station example first. Only the first row gets both parts right. In the next two the wording is right but the crop either points to the neighbouring word or misses part of the answer. For a [Chinese question about Chater House](examples/zh-E/request.png), the reader [wrote J](examples/zh-E/answer.png), selected [A](examples/zh-E/evidence.png) and missed the intended E. **A selection is a prediction. Check the source.** The historical photographs do not give current travel directions.

## Install

Use Python 3.10 on Linux with a 24 GB CUDA device, Pillow with RAQM and the [fonts listed here](../shared-reader/#start-with-a-short-checkout). Allow about 50 GiB for the first download and cache. This installation shares the pretrained Qwen3-VL-8B-Instruct weights. The adapted reader, learned spatial distribution, full-resolution original and 16.08M visual localiser each play a separate role.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git reading
cd reading
rev=a9ccee2987d400e57d7e578736e3fb89da98ed80
{ git show "$rev:answer-scene-files.txt"; echo '/evidence/stream-v1/printed-address/sources/'; } | git sparse-checkout set --no-cone --stdin
git checkout --detach "$rev"
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_sightline --download
python -m equisymbol.read_with_evidence --device 0 --serve
```

For a local snapshot, use `--folder /path/to/snapshot` in place of `--download` and supply the same option to the reader. Open [the local desk](http://127.0.0.1:8198/) on the same machine once the address appears. Type a question and use **Ask** for dialogue. For a sign, open a photo and choose **Answer + show area**. Use **Read as page** on either output to start a new question on the marks. New readings can disagree. Stop the server with Ctrl+C before starting another process on that GPU.

## From a terminal

```sh
python -m equisymbol.read_with_evidence --text 'How many minutes are in two hours?' --out time
python -m equisymbol.read_with_evidence --evidence \
  --page evidence/stream-v1/printed-address/sources/station.jpg \
  --text 'Which exit letter is shown for Connaught Road Central?' --out station
python -m equisymbol.read_with_evidence --evidence \
  --page station/evidence.eqg --text 'What is written here?' --out reread
```

Use a new output directory for each call. Substitute `--glyphs question.eqg`, `--tokens ids.json` (native vocabulary and integer IDs) or `--image question.png` for typed input. A photograph keeps stored pixel coordinates in the command line reader. The browser displays its imported page in presentation orientation. Known typed glyphs get the short-answer instruction when absent. Images of questions and unfamiliar glyphs keep their original layout. Inspect `request.png` to see the actual question presented. `reply.json` records the writer's stop, both coordinates with and without the answer, and file hashes. `marked.png` is an annotated overview. The `evidence.eqg` stream contains a single full-resolution image glyph with no text label.

## 中文使用方法

按上面的步骤安装并启动，在本机打开[阅读界面](http://127.0.0.1:8198/?lang=zh)。直接输入问题即可对话，无需图片。看路牌时打开照片，输入“前往干諾道中的出口是哪個英文字母？”并点击“回答并标出位置”。“回答”是模型写出的字形，“原图裁片”是模型选中的原始像素。两者都可以下载，或点“作为新原稿”接着提问。框选位置可能错误，请对照原图核实。

## What the measurements establish

The [full comparison](../conditional-ink/result.json) covers 4,525 human questions on 4,000 EST-VQA test photographs. With the spelling held fixed, changing the earlier search to the trained dense visual field raised exact, stopped answers in the annotated area from 1,773 to 2,562. Of the 3,536 exact spellings, 974 still had the wrong location. The [protocol](protocol.md) required the combined application to reproduce the 16 first distinct photographs per language. All [32 matched](check.json) through the answers, stops, observations, spatial distributions, coordinates and original marks. No test pictures are redistributed.

All [24 sign questions](../printed-address/examples.json) stopped, 23 gave the intended wording and 15 changed the crop relative to the map and scene alone. Twenty-two questions concern the same station. These previously inspected examples measure operation of the interface. They cannot estimate accuracy on new scenes. The [replay](replay.json) also covers typed text, native IDs, glyphs, a pictured question and re-reading emitted marks on the first example. All five answers read MERCER. [Browser checks](display.json) cover four of the same photo questions and the ordinary question, 20 downloads, and five screenshots.

On one RTX 4090 D the whole application retained 8,825,789,021 parameters including components idle on this route. The isolated package used 325,748,158 bytes for 414 project files, plus pretrained weights and dependencies. After imports, restore took 53.04 s. The first photo took 0.891 s and the median of the following 31 took 0.262 s. The median for the public signs was 0.416 s. Request times precede export and validation. The full 61-call process took 116.98 s and used 11.49 kJ from the whole-board counter, including startup, writing and checks. Peak reserved accelerator memory was 17.07 GiB. These measurements describe this machine and workload.

## Source photographs

The source pixels, excerpts, marked views and corresponding pictures in the screenshots retain the licences below. The reader cropped or resized the source and outlined its predicted area. The answer strips are model outputs.

* [Mercer Street sign, October 2012](https://commons.wikimedia.org/wiki/File%3AHK_Central_219_Queen%27s_Road_Mercer_Street_name_sign_Oct-2012.jpg), Garblesohong, Wikimedia Commons, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). [Original file](../printed-address/sources/mercer.jpg).
* [Whitty Street, January 2015](https://commons.wikimedia.org/wiki/File%3AHKU_MTR_Station_Whitty_Street_B1_sign_Queen%27s_Road_West_Shek_Tong_Tsui_Jan-2015_Wing_Wah_Mansion.jpg), YoshikiAsir, Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Original file](../printed-address/sources/whitty.jpg).
* [Central MTR station, August 2022](https://commons.wikimedia.org/wiki/File%3AHK_%E4%B8%AD%E7%92%B0%E7%AB%99_Central_MTR_Station_exit_sign_August_2022_Px3.jpg), FAIWOODAS Shaumi, Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Original file](../printed-address/sources/station.jpg).
