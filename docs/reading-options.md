# Read a Chinese question sheet

Put a short passage, its question and two to six answer choices on one page. The reader has to choose an option. It cannot say that all choices are wrong. The output is a set of rectangles cut from the original sheet, including any marks without a spelling. Use the [quotation reader](quotation-reader.md) for open questions asking about an exact passage instead.

The [comparison](../evidence/stream-v1/branch-reading/) favoured the unrestricted reader. It returned the right choice in both prints for 1,205 of 1,819 questions. The faster reader solved 1,066. These are filtered C³ test questions with prescribed layout, not a reliability estimate for arbitrary documents. The page below is for local research with fitted weights. The public repository contains code, measurements and original demonstrations. C³ data, individual test results and trained states stay private.

## On a workstation with both readers fitted

```bash
python -m equisymbol.branches.desk --study
```

Open [Read and choose](http://127.0.0.1:8199/choose?lang=en) or [选择题](http://127.0.0.1:8199/choose) on the same computer. **Find a quotation** switches tasks. Both readers share one optical network, with separate language weights. The displayed parameter count covers the selected task. Neither reader needs a GPU or calls an outside model. Press Ctrl+C in the terminal to close the local server.

1. Type or paste the passage and question. Enter one choice on each line. **Try an example** loads a question without an answer label.
2. Choose **Read the sheet**. Compare the highlighted option with the source. Turn on **Show cuts** to inspect the individual marks.
3. Save **EQS** to reopen the entire sheet. Save **EQG** for the selected marks only. You can open those marks as a separate input on the quotation page. A PNG contains the visible result. The JSON lists each raw score, source rectangle and file digest. A score orders alternatives and is not a probability of correctness.
4. For a photograph, use one column of horizontal Chinese print on white. Put two blank lines between the passage, question and each choice. Leave out option numbers. Keep the whole page below 500 visible marks. The camera can mistake a line break for a new choice. Clean screen captures work better than angled photos. **Line spacing** switches between automatic detection, the native 32-pixel rows and estimated screen lines.
5. **Open a sheet** also accepts a JSON array. Each field is a string or an array of [native content IDs](../radial/ilm/tokens.py). The first two fields are the passage and question. The remaining fields are the choices. Token arrays are decoded and printed before the reader sees them.

An EQS file contains a short header, page size, a rectangle for each mark and the same EQG carrier used for answers. Reconstruction must match the normalized grayscale PNG byte for byte. The screen reader retrieves resampling fringes at the boundary of each line and rejects a reconstruction that loses ink. It can still segment a symbol incorrectly. The file contains the complete question and choices. Keep it private for sensitive material.

## What the local reader actually returned

[![The question sheet and its visible output](../evidence/stream-v1/branch-reading/browser/cuts.png)](../evidence/stream-v1/branch-reading/browser/first.png)

The [first question](../evidence/stream-v1/branch-reading/browser/square-1/) asks when staff will rearrange the shelves. The answer is Friday. The [second](../evidence/stream-v1/branch-reading/browser/second.png) asks what the reader may still do then. The library accepts returns only. The model chose borrowing. Both selections came directly from the full reader's output.

The [21 browser calls](../evidence/stream-v1/branch-reading/browser.json) include all eight authored examples in both fonts. Full got the same three questions right in each. It made the same first selection and preserved every returned pixel through typed text, token sequences, a page PNG, reopening a downloaded EQS file and reading the marks again in the browser. A [larger screenshot](../evidence/stream-v1/branch-reading/browser/mobile.png) also produced Friday. A damaged file was refused. The same process switched to the quotation reader and back. These checks use CPU inference on the workstation and include a narrow browser viewport.

## One question from a terminal

```bash
python -m equisymbol.branches --study --arm full \
  --passage '北门只允许车辆驶出，南门只允许车辆驶入。东门正在维修，西门只供行人通行。' \
  --question '小林开车来接人，该从哪个门进入？' \
  --option 北门 --option 东门 --option 西门 --option 南门 --out drive
python -m equisymbol.branches --study --arm full --stream drive --out replay
python -m equisymbol.branches --study --arm full --page drive/page.png --out photo
```

Use a fresh directory for each answer. The command line writes the page geometry and packet separately in `sheet.json` and `sheet.eqg`. Supply the directory to `--stream`. The browser bundles both in one EQS file. Read `answer.png`, `answer.eqg` and `reading.json`. The ordinal starts at one and the choice index at zero. Add `--screen` to read a screen capture. The command line uses the Shared research condition by default. Select `--arm full` as above for the stronger control. The browser starts in Full.

## Reproduce the model

The local setup requires the [prior interval reader](../evidence/stream-v1/whole-intervals/), its optical weights, the original [C³ release](https://github.com/nlpdata/c3/tree/1f41682ebb684d63afe7c583c8f38e137fc8a826), both training faces and the study's source checks. Review the [split procedure](../research/branch_reading/reserve.py) and [training design](../evidence/stream-v1/branch-reading/protocol.md) before reproducing. The [course](../research/branch_reading/course.py) takes a verified selection and trains no eye weights. The [optimizer](../research/branch_reading/fit.py) consumes that same course once per condition. Reproduction requires new output directories and new receipts. Never replace earlier measurements or retarget old checksums.

本页面仅供本机研究。打开选择题页面，可直接输入文字，也可粘贴整张题图。原文、问题及各选项之间请留两行空白。页面显示的是模型实际选中的图像。模型会选错，尤其是方向、否定及条件变化。保存 EQS 可重新打开整道题，保存 EQG 可单独使用回答中的字形。
