# Read a sign and carry it into the next question

[中文操作](#用整张图片提问) · [Local installation](../evidence/stream-v1/illustrated-port/) · [Printed examples](../evidence/stream-v1/glyph-studio/) · [Words and translation](glyph-studio.md)

Open **EquiSymbol Glyph Studio** on the training workstation or run `ilm-glyph-studio`. With the browser open, switch tasks without reloading the full model. Run `ilm-glyph-studio --no-open` to print a local address instead. Close the terminal with Ctrl+C when finished. The [lighter web reader](https://lachlan.lazying.art/EquiSymbol/read-page.html) runs separately, without the drawing selector or arithmetic writer.

## With or without a source

**Ask a page** uses a supplied passage. Try an English or Chinese notice with two different dates. Ask about the second date, open the highlighted location and compare it with the original. For screenshots, check that the proposed reading preserved the numbers. Use the saved file as the page for a follow-up question.

**Ask directly** takes just a short question. Select **Give a short answer**. The response comes from memory and has no citation. On [questions in three scripts](../evidence/stream-v1/direct-questions/) it produced 94 exact answers in 768 printed requests. Treat the response as a suggestion to check.

**Compare solutions** takes one arithmetic problem. Choose **Compare nine attempts**, then expand **Inspect all nine attempts**. Look at the quantities and operations in the chosen reply. An answer can win [by agreement](../evidence/stream-v1/calculation-paths/) even when the steps describe a different problem.

The installed copy shows the complete calculation it selected. Expand the list to see where the other attempts disagree.

[![The installed application comparing nine solutions to a printed arithmetic question](../evidence/stream-v1/field-studio/installed/installed-solutions-en.png)](../evidence/stream-v1/field-studio/installed/installed-solutions-en.png)

## Keep working with a saved reading

The [batch guide](linked-pages.md) shows how to carry a glyph stream from one request to the next. A file ending in `.eqr` contains the original marks alongside the reading. The related [notice experiment](../evidence/stream-v1/reusing-ink/) changes a digit in a reading and asks the same question again. You can also reuse a shape with no ordinary text equivalent.

See the [workstation comparison](../evidence/stream-v1/field-studio/) for the complete recorded examples, model changes and cold start. Use job lists only from sources you trust. All commands on this page refer to the local installation.

## Read while the GPU is in use

In **Ask a page** choose **Single column** or the two-column option. Try pasting a paragraph and typing a question. **Quick quote · CPU** returns one interval and the original marks, even when training occupies the GPU. A warning indicates weak support. This reader proposes something even when the answer is missing. In the [workstation check](../evidence/stream-v1/ready-studio/), 11 of 48 questions on exchanged screenshots received no warning. Check the highlighted location before using the answer.

Use **Find a quotation · 4B** to request the larger writer. It can decline. It loads once on the first request that needs it. If the GPU is busy, the text and images stay on the form so you can still ask for a quick quotation. The window was available in 1.4 seconds with the GPU locked. The first 4B question with the GPU free took 39.0 seconds including loading. The command line for an individual question still uses the original writer.

[![The two reading buttons and a date with its source](../evidence/stream-v1/ready-studio/en.png)](../evidence/stream-v1/ready-studio/en.png)

## Ask about two numbers in one caption

To repeat the [phase comparison](../evidence/stream-v1/number-binding/), save the complete caption of [Table 1 on page 6](https://arxiv.org/pdf/2608.27370v2#page=6) as a single-column PNG named `phase.png`. We used the four caption lines rendered at 216 dpi. Choose **Find a quotation · 4B** and ask “How many GPUs did they use for Phase 1?” Leave the page in place and ask the same question about Phase 2. The larger writer returned 24 and 96. Quick quote read both numbers correctly on the page but chose 24 twice. The two modes came much closer on 60 other articles.

For the same experiment with a reusable input, put these lines in `phases.jsonl` beside the image and run `ilm-glyph-studio --batch phases.jsonl --out phases` with a new output folder.

```jsonl
{"mode":"read","page":{"file":"phase.png"}}
{"mode":"answer","page":{"reply":1},"question":"How many GPUs did they use for Phase 1?"}
{"mode":"answer","page":{"reply":1},"question":"How many GPUs did they use for Phase 2?"}
```

Compare `phases/0003/answer/reading.eqr` with `phases/0003/citation/reading.eqr`. The answer contains the writer's glyphs. The citation keeps the image cut alongside its proposed reading. Use the citation file when the precise appearance matters.

## Ask about a sign or a day on the same page

For the experimental automatic reader on the training workstation, close other GPU sessions and run `tools/ilm-paragraph` from the checkout. In **Ask a page** choose **Paragraph · Experimental**. Save [this notice](../evidence/stream-v1/mixed-quotes/examples/zh-0.png) and drop it into the page field. Ask 北門的印記是什麼？ to see the sign. Leave the image in place and ask 北門在星期幾開放？ to see the day. Try the [second printing](../evidence/stream-v1/mixed-quotes/examples/zh-1.png) with the same two questions.

[![A seal returned as a single picture with its original location](../evidence/stream-v1/mixed-quotes/examples/desktop-zh-0.png)](../evidence/stream-v1/mixed-quotes/)

The reader recovered the requested signs and days on all four English and Chinese demonstration notices. On [676 rendered article pages](../evidence/stream-v1/mixed-quotes/) it returned 545 correct drawings but only 237 correct quotations. Keep the explicit reading options available for ordinary work.

## Compare the shared writer

On the training workstation, close the GPU reader and run `ilm-single-writer` for the research version. It uses one fixed learned update across passage questions, translation, answers with steps and answers without steps. The [worked examples](../evidence/stream-v1/single-writer/) include the source files and saved replies. On both of the new arithmetic examples the number alone was wrong. Asking for the steps produced the correct result. Translation changed in three of four typed replays of the earlier batched experiment. The regular launcher retains the stronger task-specific fits.

## Ask about a whole picture

1. Open [the English gate notice](../evidence/stream-v1/glyph-studio/camera/en-0.png) and save the original PNG. In **Ask a page** drop it in **Passage**. Choose **Find a drawing · Latin print**. Ask *What is the seal at the north gate?*
2. Check the selected sign in the line and the returned crop. The detector supplies candidates automatically. There is no need to crop the picture first. Save the answer and the whole reading separately. Their `.eqr` files retain the original marks alongside the proposed reading.
3. Reopen the whole reading in Passage. Ask about the south gate. Then try [the exchanged notice](../evidence/stream-v1/glyph-studio/camera/en-1.png). Nothing in the surrounding letters changes. Compare which image came back.
4. Choose **Read only** and open a saved answer by itself. It should still contain the mark. You can also load a native token list, type a line, or use a saved mark as part of a new request.

[![Drawing selection in the local application](../evidence/stream-v1/illustrated-port/installed/en.png)](../evidence/stream-v1/illustrated-port/installed/en.png)

The notice places two historical forms of 樊 in a new sentence. The writing task selects **one occurrence**. Empty proposals give no reply. A single proposal wins regardless of the question. A square in a plain text export can indicate an unnamed shape. Keep the saved stream for the pixels. Reading the notice does not establish the name or age of either form. The drawing detector is intended for small inline marks on horizontal print. It can miss marks and confuse letters with pictures.

## Try the installed commands

Run these from a directory with room for the new output folders. On this workstation the original image is in the checkout.

```bash
p="$HOME/ProjectsLFS/RadialSpacesLearning/evidence/stream-v1/glyph-studio/camera"
ilm-glyph-studio --file "$p/en-0.png" --find latin \
  --question 'What is the seal at the north gate?' --out north
ilm-glyph-studio --file north/input/reading.eqr --find latin \
  --question 'What is the seal at the south gate?' --out south
ilm-glyph-studio --file north/answer/reading.eqr --mode read --out again
cmp north/answer/reading.eqr north/citation/reading.eqr
```

On the installed reader the first command returned glyph 31 and the second glyph 64. The two answer files differed. In both cases the answer matched the original cut. A fresh process reopened the first answer in 4.47 seconds. The writer took 35 to 49 seconds to start and answer these requests on this workstation. For several questions, keep the window open between them. [Command checks](../evidence/stream-v1/illustrated-port/terminal.json)

## Ask for the work

Use **Show steps** with an English or Chinese school problem. You can paste the entire question as text. A photograph is optional. **Final number** uses a separate fitted update and omits the equations. Compare the numbers with the problem before relying on the answer. An equation can be arithmetically true while describing the wrong operation.

```bash
ilm-glyph-studio --mode work --out books \
  --text 'The bookshop has 12 boxes of 8 books each. It sells 27 books. How many books are left?'
```

The installed model returned `12*8=96; 96-27=69 | 69` and stopped. This is a question written for the example. In a [larger comparison](../evidence/stream-v1/written-numbers/), 142 of 400 pictured problems with changed numbers still had incorrect final answers with the step writer.

## 用整张图片提问

同一页有多个数字时，请分别核对答案和高亮的原文。我们在同一段图注中先问第一阶段用了多少张显卡，再问第二阶段。大模型分别答出 24 和 96，小模型两次都选了 24。要保留原字形，请打开 `citation/reading.eqr`。这里同时保存了原图和模型辨认出的字形。

有原文时选 **页面问答**，可以直接输入或粘贴截图，回答后请核对高亮位置。只有问题时选 **直接提问**，再点 **简短回答**。这种回答没有引文，三种文字的 768 道印刷问题中只有 94 道答对。请另行核实。

算术题也可以选 **多次列式**，点 **比较九次作答**，展开 **查看九次作答**。入选的是模型写出的一整条答案。多次算出同一数字，仍可能把题意理解错。

想连续处理多页，或把答案的原始笔画放进下一次提问，请看[批量处理](linked-pages.md#批量处理)。

在“页面问答”下选择单栏或双栏，再点**快速摘录 · CPU**。训练占用显卡时也能提问、保存并重新打开字形流。它总会摘取一段话。把页面换成无关截图后，48 道题里有 11 道仍未触发警告，请核对原图。需要较大模型时点**查找引文 · 4B**，首次加载可能要等约一分钟。显卡忙时会保留输入。

[查看中文界面的实际回答](../evidence/stream-v1/ready-studio/zh.png)

在训练工作站打开 **EquiSymbol 字形工作台**，或运行 `ilm-glyph-studio`。可以直接输入正文和问题，也能粘贴截图、打开字形流、读入本模型的词元编号。无需上传图片。

1. 选择 **页面问答**，打开[整张中文通知](../evidence/stream-v1/glyph-studio/camera/zh-0.png)。在识读方式里选择 **寻找图形 · 中文**，问「北門的印記是什麼？」。模型会自动寻找行内图形。核对所选位置，再看答案的原图。
2. 把整页和答案分别保存为字形流。打开整页的 `.eqr` 文件，改问南门。也可以试试[印记互换后的通知](../evidence/stream-v1/glyph-studio/camera/zh-1.png)。选择 **只读** 可以重新查看单独的答案。文字预览有时只能显示方框，字形流会保留真实笔画。
3. 这个功能每次只选一个图形。若只找到一个候选，换问题也不会改变选择。找不到候选时没有答案。选对图形也不能据此判断古文字的读音、含义或年代。
4. 算术题选 **列式** 或 **报数**。请先核对识读出的题目和运算关系。结果可能出错，列式和报数也可能不一致。

[中文界面](../evidence/stream-v1/illustrated-port/installed/zh.png) · [对照实验](../evidence/stream-v1/marked-paragraphs/) · [算术实验](../evidence/stream-v1/written-numbers/)
