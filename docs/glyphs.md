# Ask about a passage

Run `equisymbol` on the training workstation. The **Visual reader** opens in your browser. The terminal prints its address. Leave the terminal open and press **Ctrl+C** there when you finish. The default reader uses the CPU and makes no request to a writing assistant.

## Read a page before asking a question

Choose **Read only**. Attach an image under **Passage** or paste a few lines of English or Chinese. You can also open an EQG glyph stream, EQR pair, saved paragraph PNG, a JSON array of this reader’s IDs or a trusted local PDF page. The reader makes one ordered stream of observed shapes and a second stream of proposed readings. Select a mark to see its location. **Next** beside the count of matching pixels cycles through the other occurrences. The comparison removes white margins and retains exact color and opacity. Variations in stroke weight can break a match. Blank cells do not count.

On a picture, choose **Both views · EQR** to keep the two streams together. You can drop this file into the passage box for a later question. The main reader uses the saved reading and quotes evidence from the original marks on a newly laid out sheet. Keep the source file for its original page layout. To keep only the proposal, choose **Answer** in the export menu and save **EQG**. Save the **Original page** version to keep only what the reader saw. EQG keeps shapes without a character code.

**Ask about this page** returns to question mode. On an uncut image, the question reader uses its own camera and can disagree with the initial reading. Reopen the EQR or use the answer as your next passage to keep the first reading fixed. Check every highlighted passage and number in the source, especially in unfamiliar print.

[See a reading on desktop and phone](../evidence/stream-v1/reading-room/) · [Save both streams from Python](glyphs-cli.md#turn-a-picture-into-a-reusable-glyph-stream)

## Keep the answer

**Save a paragraph you can use as input.** Under a reply, choose **Save paragraph PNG**. You can read the PNG in an image viewer. Press **Clear**, attach it under **Passage** or **Question** and ask again. The reader recovers each drawn mark from the actual pixels, including unfamiliar signs. Use the file as saved. A screenshot or a copy stripped of its layout data goes to the camera as an ordinary image. If there is no paragraph button, choose **Answer** in the save panel and use **EQG**. The original `ilm-link` entry still runs the grid reader.

[![The model quoted a sentence from the second pictured notice](../evidence/stream-v1/paragraph-png/reader/desktop/note-2-photo.png)](../evidence/stream-v1/paragraph-png/)

[Open a saved reading](https://lachlan.lazying.art/EquiSymbol/reading/camera.html) · [Inspect a calculation](https://lachlan.lazying.art/EquiSymbol/reading/calculation.html) · [Commands and Python](glyphs-cli.md)

The saved pages show what the model received and what it answered. They open without running the model. To try a different question, launch the reader and enter your own passage or picture.

[![The reader inspecting a pictured question](../evidence/stream-v1/visual-desk/screens/photos.png)](https://lachlan.lazying.art/EquiSymbol/reading/camera.html)

For a short report try [two figures and their difference](../evidence/stream-v1/return-value/desk/). For Chinese print try [the same questions in three fonts](../evidence/stream-v1/reading-chain/desk/). The original `ilm-glyphs` command still opens the earlier set of readers.

## First reading

1. Choose **Load example**, then **Read and answer**. The page is a published note about receipt scans. The two files contain the passage and question. The reader decides which marks to return.
2. In **Inspect marks**, tap a mark to view the actual pixels and coordinates. **Selected ink** shows the quotation. **Suggested evidence** is the reader's estimate of a useful region. It can be wrong or incomplete. For an answer from the learned set, no quotation is highlighted.
3. Choose **Second question** and read again. The previous question can provide context. Change the passage to start over. The answer itself never enters a follow-up unless you explicitly reuse it.
4. Under **Save**, choose **Answer**, then **EQG**. Open the downloaded file through **Add file** on a new passage. **Use as passage** does the same thing without writing a file.

## Put an answer in another question

Suppose one page names a place and a second page lists populations. You can carry the place name over exactly as the first reader wrote it.

1. Read the first page and inspect the answer. Choose **Insert into question**. To use an older answer, add its EQG file to the question field and choose **Add words around this strip**.
2. In **Before the strip**, enter `What is the population of ` with the trailing space. In **After the strip**, enter `?`. Check the preview. The limit is 256 marks, including the answer and spaces.
3. Choose **Save EQG** if you want to keep the assembled question. Choose **Set question**. This clears the earlier question history.
4. Replace the passage with the second page. Check that the question still shows the inserted marks. Choose **Read and answer**. Inspect the new quotation on the new page.

To try this with two pictures and a question, [open the eclipse example](../evidence/stream-v1/question-desk/). Use the same second page for both eclipses. This reader works one question at a time. You decide what to ask next. A wrong first answer can send the reader to the wrong row.

### Follow an English quotation with the adapted reader

On the training workstation, close the reader first. Right-click **EquiSymbol Visual Reader** and choose **Carry a reply between English pages** where desktop actions are supported. You can also run `ilm-follow`. The selected reader uses the same fields and answer files. Read the first page, choose **Insert into question**, supply the words around the answer, and replace the original page with the second. Inspect the marks in the new question before reading. A missing first answer stops the transfer.

[The adapted model](../evidence/stream-v1/retained-actions/) got both steps right on 33 of 92 new pictured problems, compared with 15 for the earlier model. The test supplied the passages and the two questions. Check the first quotation before relying on the second answer. The normal desktop launch still opens `ilm-link`. It is the better choice for the Chinese examples. On the [typed lunar question](../evidence/stream-v1/question-desk/second/), `ilm-follow` returned a zero where the usual bilingual reader returned 地球.

### Ask one question across two English pages

Close the current reader and run `ilm-across` on the training workstation. Choose the two pages in reading order. The first should identify a subject, the second should give the requested fact about it. Enter a single question. The model reads the first page, places its actual answer glyphs before the question, and reads the second page with that longer question. A refusal at the first step stops the reading. Inspect both selections. A red underline means the original crop and the working glyph differ. This can happen across a whole line when the font changes. The final answer can look right even when the first one is wrong.

For a saved reading, use a new output directory. Each input can be typed or supplied from a file. The following command uses two existing page images and a question saved as a glyph stream.

```bash
ilm-across ask --first-file first.png --second-file second.png \
  --question-file question.eqg --out reading
```

Use `--question "…"` to type the question instead. To select a page from a trusted PDF, use `--first-file report.pdf --first-number 3`. Page numbers start at one.

This [experimental option](../evidence/stream-v1/two-readings/) uses Carry. On [256 paired printed questions](../evidence/stream-v1/crossed-lessons/), it got both steps right 83 times. Further training increased that count to 108, still below the threshold for replacing this reader.

## Bring your own page

Paste text, a screenshot or a photograph of a single horizontal column. Either field accepts its own file. For screenshots choose **English · Screenshots**, then compare **Original page** with **Page as read**. The latter appears when the camera proposed different marks. You can inspect the question the same way. Use a sharp crop if the camera merges columns. Text and EQG can be used without a picture. For the IDs option, use a JSON array exported from this desk. Other models can give the same numbers different meanings.

The limits are 4,096 page marks, 256 question marks and 16 MiB per upload. The reader includes the previous question when both fit with a separating space. **How it was read** records whether this happened. Mark numbers start at one on screen. The downloaded region record uses zero-based start and exclusive stop coordinates.

## Use the same reader in English and Chinese

Choose **English & Chinese · Answer or calculate**. Read a short passage with one question. The model can quote part of the page, select numbers for a calculation or leave an answer blank. Inspect the highlighted operand positions and operation. A fixed decimal calculator evaluates the selected operation. The reader decides where to look and which operation to try.

Try the [English page](../evidence/stream-v1/retained-answers/example/en/page.png) with [its first question](../evidence/stream-v1/retained-answers/example/en/q1.png). Or open [the Chinese version](../evidence/stream-v1/retained-answers/example/zh/page.png) with [the Chinese question](../evidence/stream-v1/retained-answers/example/zh/q1.png). You can type instead. For instance, ask **留出了多少张扫描件？** The page says 147. Compare the answer with the page even if the model sounds certain. A wrong operation, misplaced number or missed refusal can look plausible.

The bilingual reader handles one question at a time. You can save each answer as an EQG and combine it with other marks. The [worked example](../evidence/stream-v1/retained-answers/#a-worked-example-in-two-languages) uses the third and fourth replies to make a shorter passage for a new calculation. The same page marks can have different interpretations under different questions. Save the source image as well if you want the reader to look again.

## Ask again after closing the browser

Choose **English · Screenshots**. Read an image of a passage with a question. With **Keep both views**, the next question sees the camera's proposed reading and can still quote the original marks. It can use the preceding question too. To make this work across sessions, choose **Original page** under **Save** and select **Both views · EQR**. The file holds the cropped marks in reading order and the reader's proposed marks, one for each position. Save a pictured question separately under **Question as read**.

Try the [page](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/paired-stream/example/page.eqr), [first question](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/paired-stream/example/first.eqr) and [second question](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/paired-stream/example/second.eqr). Save the files locally. Open the page in the passage field and the first question in the question field. Read once, then start a fresh reading with the same page and the other question. Each question stands on its own. [Open the original screenshot](../evidence/stream-v1/visual-desk/camera/page.png) to compare the proposed marks with the original printing.

An **EQG** is a single stream. Use it when the marks themselves are the input, including a returned answer. An **EQR** lets the model use an earlier reading of the same shapes. The page contains no stored question or reply. Treat both layers as input from the file's author. A checksum detects accidental damage. Retain the original picture if you need page coordinates, layout or a way to check what the camera missed. The saved EQR shows a new sheet of marks with new coordinates. [What changed on 26 report questions](../evidence/stream-v1/paired-stream/)

## Keep an unfamiliar sign

Choose the original page or the answer in **Inspect marks**. Tap the first sign, choose **Select marks**, tap the last and choose **Get selection**. The reader copies those cells in reading order. Save the selection or send it to either input. Nothing has to assign the sign a spelling. A correct copy does not establish a correct interpretation.

* **EQG** keeps physical cells and their order, even when some marks have no name.
* **PNG** is a picture for viewing. **Framed PNG**, when offered on the answer, carries visible rulers for lossless reuse. An ordinary screenshot may lead to a new optical interpretation.
* **TXT** and **IDs** appear only when the complete spelling survives readback. Each token need not correspond to exactly one glyph.
* **Record** saves the reader identity, coordinates, times and available spellings for all mark streams in this reading. Treat the record and any downloads as private if the passage is private.

## Follow a question across readings

Choose **English · Conversation**. Your next question can refer to a place the model was considering on the previous turn. Keep **Include the previous question** checked to use that history.

Under **Next focus**, compare the peaks along the page. Height shows the square root of each mark’s weight. Tap a position to see the corresponding source mark. The bar describes a prediction for the next step. The quoted answer is shown separately. Save a **Bookmark** if you want to close the window. Open the same page in another reading, select the same reader, then choose **Open bookmark**. You can also open a bookmark made by [the local command](glyphs-cli.md).

This reader keeps a short visual memory. An earlier question can be dropped if it would make the combined query longer than 256 marks. It does not retain a transcript of the conversation. Bookmarks contain the actual question marks and a location distribution. Keep them private.

## Choose a reading task

* **English · Passage** returns a quotation or a short learned response. Its suggested region can help you check the original.
* **English · Screenshots** uses a line camera. Start with one column of horizontal print.
* **Chinese & English · Find evidence** can leave a question unanswered. It considers one question at a time. Its cutoff is a model decision. The page can contain the answer even when the reader declines.
* **Chinese · Character history** looks up one character in two local illustrated dictionaries. Enter a question containing the character or show its printed form. Open the source page and check the column. The drawings come from the books and retain their printed order. A sequence can have a mistaken heading or incomplete drawings. It cannot by itself explain a character's etymology.
* **English & Chinese · Answer or calculate** uses the same trained model to locate a quotation, select an arithmetic operation or decline in either language. Ask one complete question at a time.
* **English & Chinese · Read or calculate a number** chooses whether to read a printed value, quote words, calculate or decline. Check both operands. The model sometimes repeats a value instead of calculating.
* **Chinese · Look again** opens with `ilm-glance` on the training workstation. It returns to the image for a closer view of uncertain characters. Try the [three styles and saved replies](../evidence/stream-v1/local-glance/). It answered 201 of 904 questions on two original typefaces and none of 452 on QingKe HuangYou. Check important details against the source.
* **Chinese · Read both sides of a mark** uses the marks before and after the one in question. This can help in long passages, but it can change a name. Inspect the [original and estimated marks](../evidence/stream-v1/two-sided-ink/desk/).
* **Chinese · Printed styles** can read two pictured inputs and use the previous question. Its evaluation used digital fonts.
* **English · Numbers** can select numbers and return an arithmetic result. Verify each highlighted quantity and the operation against the passage.
* **English · Review evidence** looks for a quotation in a single review. A blank reply means the reader declined to answer. It can also pick a sentence that expresses the wrong opinion.

Readers marked **Research only** have limited evidence or missed a criterion in a recorded trial. [The results](../evidence/stream-v1/visual-desk/) give the scope of each comparison.

## Open a report

Select a PDF as the page input, choose the page number and inspect the preview before submitting. Use a trusted local document of at most 16 MiB. The camera receives the rendered page. It cannot query hidden text in the PDF. A table of contents, a scan with a wide margin or a layout with several columns may need a more specific image. Try the same question on a clear screenshot of one section and check what changed.

## Save a whole reading

Choose **Save full reading**. A single HTML file holds the page, the question, the proposed answer, the locations and the available downloads. Save it somewhere private. It works with the reader stopped and the computer offline. Open [the first answer](https://lachlan.lazying.art/EquiSymbol/reading/first.html) and [the follow-up](https://lachlan.lazying.art/EquiSymbol/reading/second.html) to compare the same source. Download an EQG to keep using its marks.

A saved reading can include a complete book page or a private message. Treat the file like the original. Words and IDs will be missing when the stream includes an unnamed mark. The drawing itself is still available.

If you reopen **Original page** as a single EQG, the camera’s proposed reading is missing. **English · Screenshots** can save it with **Both views · EQR**. An identical set of crops can give a different answer. Save the full reading as well. The [four questions and calculation](../evidence/stream-v1/visual-desk/) show where that difference mattered.

## Separate writing

To discuss a page, run `ilm-glyphs --writer 8b` with one compatible GPU available. Select **Visual reader** in [Daily](daily.md). Return to **Chat** to write, translate or ask a broader question. **Discuss answer** attaches the actual answer packet. The companion is Qwen3-VL-8B-Instruct. Its responses are separate from the visual reader's quotations. Check dates, names and quantities yourself.

## Limits

The reader works best when the passage contains the answer. A quotation may copy the wrong number perfectly. Read the surrounding text before using it. A learned short reply has no verified position in the passage. The model scores in the record are uncalibrated. A full book, handwriting and a complicated table can all require a different reader.

Run `tools/ilm-glyphs --check` from the repository to verify the installed native readers. The launch scripts use workstation paths and local weights. A source checkout alone does not contain the complete models.
