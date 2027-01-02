[English](README.md) · [العربية](i18n/README.ar.md) · [Español](i18n/README.es.md) · [Français](i18n/README.fr.md) · [日本語](i18n/README.ja.md) · [한국어](i18n/README.ko.md) · [Tiếng Việt](i18n/README.vi.md) · [中文 (简体)](i18n/README.zh-Hans.md) · [中文（繁體）](i18n/README.zh-Hant.md) · [Deutsch](i18n/README.de.md) · [Русский](i18n/README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

**[Read a page · 从字形读懂一页](https://lachlan.lazying.art/EquiSymbol/read-page.html)** · [Offline and Python](docs/read.md) · [Results and costs](evidence/stream-v1/coherent-reading/) · [Earlier reader](https://lachlan.lazying.art/EquiSymbol/read.html)

Type a paragraph, drop in a picture or open a saved glyph stream. Ask a question in writing or in print. The answer includes the marks cut from the page and the model’s reading of them. Use the answer as the next passage or save both layers together. The combined reader runs in your browser and has a downloadable offline edition.

It quoted **38 of 48** exact answers from [museum website screenshots](evidence/stream-v1/museum-screens/) and **0 of 48** when given different screenshots. With both inputs pictured on previously evaluated development passages, it found 204/256 English, 162/256 simplified Chinese and 134/246 traditional Chinese answers. Check the highlight. It can choose a nearby phrase even when the question has no answer. The optional evidence check is weak on external Chinese questions.

[![The morning meeting place in Traditional Chinese, with the original ink, the reading and the location on the page](evidence/stream-v1/coherent-reading/examples/desktop-tc.png)](https://lachlan.lazying.art/EquiSymbol/read-page.html)

**[Glyph Studio · 字形工作台](docs/illustrated.md)** · [An entire illustrated line](evidence/stream-v1/glyph-studio/trial/en-0.png) · [Saved answer](evidence/stream-v1/glyph-studio/trial/en-0-answer-0.eqr) · [On the workstation](evidence/stream-v1/illustrated-port/)

[Reuse a saved page or a few selected glyphs](docs/linked-pages.md) · [First answer in 20.65 seconds](evidence/stream-v1/first-pass/) · [Compare nine calculations on 250 pictured problems](evidence/stream-v1/ordinary-work/)

[连续提问或拼接字形](docs/linked-pages.md#批量处理) · [查看九次作答](evidence/stream-v1/field-studio/installed/installed-solutions-zh.png)

Run `ilm-glyph-studio` on the training workstation. [Quick quote](docs/illustrated.md#read-while-the-gpu-is-in-use) runs on the CPU, including during training. The larger 4B writer loads on demand. Drop in a notice and ask which sign marks the north gate. The model finds the drawings in the line and returns the selected ink. Save a glyph as the next input, even if it has no character code. You can also type, translate or ask for the steps of a calculation. The installation uses a local Qwen3 4B language model with trained visual components and task-specific weights. It can misread the page, pick the wrong sign or give a plausible but incorrect calculation. Check the original.

[![Selecting the sign at the north gate in the installed version](evidence/stream-v1/illustrated-port/installed/en.png)](docs/illustrated.md)

**[Earlier edition with built-in example](docs/glyph-studio.md)** · [Download a citation with both layers](evidence/stream-v1/studio-ink/examples/sample-citation.eqr) · [What changes when two drawings trade places](evidence/stream-v1/studio-ink/) · [Private installation](evidence/stream-v1/studio-port/)

On the training workstation run `ilm-unified`. Ask a question about a picture, type directly or give it a saved answer. Mark any part of the stream and use it as a new passage or question. A local sign can be a picture with no character code. The writer can quote that sign by its place in this request. It cannot infer the sign’s history from its temporary address. The 4B edition uses local weights. The web edition above runs without this installation.

[![An unencoded local drawing returned as the answer and as the original cut](evidence/stream-v1/studio-ink/examples/desktop-unlisted.png)](docs/glyph-studio.md)

**[Local 4B reader and writer](docs/read-write.md)** · [A Chinese question about an English image](evidence/stream-v1/answer-runs/examples/desktop-cross.png) · [Saved answer](evidence/stream-v1/answer-runs/examples/desktop-cross-answer.eqr) · [Training and limits](evidence/stream-v1/answer-runs/)

The workstation edition uses one pretrained body with separate updates for answering and translating. On the same pictured questions, learning to quote raised exact answers from 96 to 216 of 256 in English and from 58 to 173 of 256 in Simplified Chinese. A Chinese question on an English page gave the correct English answer in 61 of 96 cases. The reader can decline a question. It still missed 100 of 128 answerable questions on DuReader Checklist.

**[Follow a quotation on the page](evidence/stream-v1/pictured-reading/)** · [Try the two-column example](docs/read-write.md#check-a-quotation-on-the-original-picture) · [Reopen the answer](evidence/stream-v1/pictured-reading/examples/desktop-columns.eqr)

On the workstation, run `ilm-read-write`. Choose **Detect two columns** on a page with two independent columns. Compare the highlighted location with the original picture. If the same words occur twice, step through both matches. On 36 English and Traditional Chinese library screenshots the reader located 69 of 144 requested fields when reading across rows. Column detection recovered 27 more. [Making all 10,120 recognized glyphs available for quotation](evidence/stream-v1/full-script/) added 21 more, for 117 of 144.

[![The model’s answer highlighted in the second column](evidence/stream-v1/pictured-reading/examples/desktop-columns-map.png)](evidence/stream-v1/pictured-reading/examples/desktop-columns.png)

### What each component contributes

**[Read Traditional Chinese · 讀繁體](https://lachlan.lazying.art/EquiSymbol/read-traditional.html)** · [How the two forms share one key](evidence/stream-v1/script-twins/) · [Phone view](evidence/stream-v1/script-twins/examples/phone-zh.png)

A new camera recognizes 1,834 additional forms. The reader can compare 書 and 书 under one key and still return the spelling it saw. With both changes, exact answers rose from 60 to **134 of 246** on typeset questions and passages from DRCD development. The two earlier language panels changed by two answers each, up in English and down in simplified Chinese.

**[Can the page answer? · 原文里有答案吗？](https://lachlan.lazying.art/EquiSymbol/read-evidence.html)** · [Tests and tradeoffs](evidence/stream-v1/evidence-pass/) · [Inspect a withheld answer](evidence/stream-v1/evidence-pass/examples/desktop-en-changed.png)

This optional reader learned to withhold a quotation when the passage appears to lack an answer. On printed English pages it answered one question exactly and declined an unsupported one on 71/128 pages. A threshold on span confidence did both on 19. On an external Chinese set only 19/179 displayed answers were exact. Always check the highlighted words.

**[Read tilted print · 阅读倾斜文字](https://lachlan.lazying.art/EquiSymbol/read-angle.html)** · [Inspect the original marks](evidence/stream-v1/slanted-print/)

The reader estimates page and question angles separately. On rotated print, exact answers rose from 0 to 78 of 96 in English and from 3 to 62 of 96 in Chinese. Full receipt scans remain difficult.

## More ways to read and write

Read a question, a page or the model's own answer as a stream of visible marks. A reply can mix ordinary words with a drawing from an illustrated dictionary. Save that reply and ask the model to read it again. The strokes survive even when the drawing has no character code.

**[Start here · 从这里开始](docs/reading.md)** · [What the models can do](evidence/stream-v1/) · [Visual Reader](docs/glyphs.md) · [Try a saved reading](https://lachlan.lazying.art/EquiSymbol/reading/camera.html) · [Trace a calculation](https://lachlan.lazying.art/EquiSymbol/reading/calculation.html) · [Python and CLI](docs/glyphs-cli.md)

**[Read a page without a question](evidence/stream-v1/reading-room/)** · [Command line and Python](docs/glyphs-cli.md#turn-a-picture-into-a-reusable-glyph-stream)

On the training workstation launch `equisymbol` or open **EquiSymbol Visual Reader**. Type a page, show an image or reopen an earlier answer. Choose **Read only** to compare the original marks with the camera’s reading, one glyph at a time. Save both layers in one file and use them to ask a new question. The reader runs on the CPU. You can also [place an answer inside a new question](evidence/stream-v1/question-desk/) or [compare two pages in the browser](https://lachlan.lazying.art/EquiSymbol/reading/link.html?lang=en) · [中文演示](https://lachlan.lazying.art/EquiSymbol/reading/link.html?lang=zh). The optional chat companion is separate.

[![The same page as a picture and as reusable glyphs, with the source rectangle for each mark](evidence/stream-v1/reading-room/reader/desktop/en-picture.png)](evidence/stream-v1/reading-room/)

**[Ask one question across two English pages](evidence/stream-v1/two-readings/).** The first reply becomes part of the question on page two. Try `equisymbol --start across` on the training workstation or inspect [the original screen](evidence/stream-v1/two-readings/reader/desktop/print0/second.png). The experimental reader got both steps right on 83 of 256 pictured questions. [Additional training](evidence/stream-v1/crossed-lessons/) raised this to 108, below the threshold for replacing the reader. [Teaching the model where to stop](evidence/stream-v1/quote-ends/) gave one more question correct on both pages than matched practice in a new group of 256.

**[Save a reply as a reusable paragraph](evidence/stream-v1/paragraph-png/).** Open the PNG in an image viewer or attach it to another question. The reader recovered every mark of 3,809 model replies from their visible pixels and layout. Those replies include the mistakes.

[![A sentence quoted by the reader, saved as a reusable PNG](evidence/stream-v1/paragraph-png/reader/desktop/note-2-photo-paragraph.png)](evidence/stream-v1/paragraph-png/reader/desktop/note-2-photo.png)

**[Teach the reader to find a quotation](docs/quotation.md).** With 662,374 adjustable parameters the native reader found 1,205 exact answers on 3,809 pictured questions, up from 211. The update occupies 2.66 MB and requires the original model. A larger update gave 1,260 exact answers. Both require a relevant passage. [See both replies and the comparison on 20 held-out privacy notices](evidence/stream-v1/notice-lessons/).

[![A printed page and question in the local Visual Reader](evidence/stream-v1/visual-desk/screens/photos.png)](docs/glyphs.md)

On [2,140 questions about customer reviews](evidence/stream-v1/review-reading/), targeted training raised the balanced score from 40.26 to 60.73. On [complete pages from tropical cyclone reports](evidence/stream-v1/visual-desk/reports-result.md), the earlier screenshot reader located the correct words only 9 times in 26 questions. Check the evidence before using an answer. [The saved examples](evidence/stream-v1/visual-desk/) let you examine actual replies without installing weights. They preserve individual readings and cannot answer new questions.

**[EquiSymbol Daily](docs/daily.md)** · [中文示例](evidence/stream-v1/day/screens/phone-chat.png) · [Accuracy and errors](evidence/stream-v1/day/) · [The independent visual reader](evidence/stream-v1/paired-clocks/)

On the training workstation, run `ilm-daily` or open **EquiSymbol Daily**. Type a message, paste a screenshot or choose a page of a PDF. **To glyphs** pairs each mark with the camera’s reading. Keep the raw ink when a sign has no name. Lines can answer directly on short English passages. A local Qwen3-VL companion handles open conversation. The interface identifies the responding model.

[![Select one letter and inspect its location on the original screenshot](evidence/stream-v1/day/screens/desktop-glyphs.png)](docs/daily.md)

**[Read a receipt on CPU](docs/receipts.md)** · [Desktop example](evidence/stream-v1/receipt-transfer/portable/en-US.png) · [中文示例](evidence/stream-v1/receipt-transfer/portable/zh-CN.png) · [Batch and Python](docs/receipts.md#process-several-photographs-directly)

**[Ask about a PDF or screenshot](docs/document-reader.md)** · [Desktop](evidence/stream-v1/document-desk/gpu/desktop.png) · [手机界面](evidence/stream-v1/document-desk/gpu/mobile.png) · [What changed when the workshop moved?](evidence/stream-v1/document-desk/)

**[Try the character atlas](https://lachlan.lazying.art/EquiSymbol/eyes/?lang=en)** · **[中文试用](https://lachlan.lazying.art/EquiSymbol/eyes/)** · **[Run on one GPU](docs/one-reader.md)** · **[Read a Chinese passage on CPU](docs/leaf.md)** · [Quote the page](docs/quotation-reader.md) · **[Read a question sheet](docs/reading-options.md)** · **[Use from Python](docs/language.md)** · **[Train on your pages](docs/teach-pages.md)** · [中文](docs/language.md#中文) · [Edit recorded glyphs in your browser](https://lachlan.lazying.art/EquiSymbol/marks.html)

[![The reader points to 馬 in the printed question and returns two original forms](evidence/stream-v1/atlas-browser/screens/zh-first.png)](https://lachlan.lazying.art/EquiSymbol/eyes/)

The [browser reader](evidence/stream-v1/atlas-browser/) takes a typed question, printed image or saved marks. Its 247,430 learned parameters locate the subject and read the requested script names. It returns drawings from a 1,628-character atlas and can confuse part of the instruction with the character you meant. On the same 96 subjects it got two forms in both orders and both fonts for all 96 in English and 64 in Chinese. [Inspect the missed questions](evidence/stream-v1/point-and-read/). Use the local reader below for general questions.

**[One visual reader for two kinds of question](docs/leaf.md)** · [See the actual browser](evidence/stream-v1/united-reading/leaf/first.png) · [See an enlargement error](evidence/stream-v1/united-reading/leaf/camera.png)

The same 85.8M reader found both answers in both prints on [82 of 275 Chinese passages](evidence/stream-v1/united-reading/) and chose the right alternative in both prints on 1,199 of 1,819 questions. On [128 timed images](evidence/stream-v1/rapid-reading/) it matched the 8B writer’s 75 correct answers in 0.93 versus 99.84 seconds, gaining four answers on novels and losing four on exams. This measures warm quotation latency. The model remains a local research option.

On [1,389 Chinese logic questions](evidence/stream-v1/reading-cycle/), further training on answer labels raised the score from 374 to 579 correct in both prints. Two readers also learned from an 8B teacher. Averaging its scores gave 583 and correcting for position gave 584. Neither improvement over labels alone was conclusive. [Try the local research checkpoints](docs/leaf.md#inspect-a-chinese-logic-checkpoint) or inspect [two questions where first and last matter](evidence/stream-v1/reading-cycle/#two-notices-for-local-inspection).

### Try a reading

```python
from pathlib import Path
from equisymbol.language import open_model

with open_model() as reader:
    reply = reader.ask("Which column has the largest value?", page=Path("table.png"), arm="ink")
    print(reply.text, reply.stop)
    reply.save("my-answer")
```

[Install the Python reader](docs/language.md#start-on-one-gpu) before running the example. Use your own file or omit `page` to ask a question directly. A typed question is printed first. Token IDs, a photograph or a saved EQG file can supply the same input. New answers run locally with [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) as the shared vision and language backbone. The public browser viewer edits recorded answers offline.

[Check the nine-turn session](evidence/stream-v1/one-reader/) with a local course in one tab and a book in the other. On 384 questions about other tables, [continued training](evidence/stream-v1/local-lessons/) gave 252 exact answers, against 250 before the course and 257 for the original reader. With the wrong page it gave 18.

### A question the reader cannot answer by quotation

An [85.84-million-parameter reader](evidence/stream-v1/branch-reading/) can read a Chinese passage, question and possible answers in one picture. It returned the right original strokes in both prints for 1,205 of 1,819 questions. In 891 of those successes, the answer was absent from the passage. This study uses a filtered C³ test set and a pretrained Chinese reader. The new weights stay local.

[![The local reader chooses Friday on a library notice](evidence/stream-v1/branch-reading/browser/first.png)](docs/reading-options.md)

[Try a different notice](docs/reading-options.md) or [inspect the next question it missed](evidence/stream-v1/branch-reading/browser/second.png). The same research release solved only three of eight separately written examples in both fonts.

### What the eye changes

- **Layout.** On 192 Chinese reading questions in a tight square grid, changing blank bands alone raised exact answers from 0 to 75. The same reader already got 70 right in proportional print. [Inspect the comparison](evidence/stream-v1/spacing-transfer/).
- **Learning.** A trained update with 81,920 coefficients raised the number of passages with two correct answers from 23 to 100 out of 256. It tied a much larger update on this measure and lost on other tasks. The 8.77 billion shared parameters are still needed. [See scores, weights and costs](evidence/stream-v1/reading-rotation/).
- **Illustration.** [See the original marks in a reply about 山](evidence/stream-v1/open-library/browser/). Historical pictures come from sources. The model can select the wrong period or attribute the wrong meaning to a drawing. [Inspect the selection errors](evidence/stream-v1/page-alphabet/).

[Research article](paper/glyph-stream/nature.pdf) · [Technical preprint](paper/glyph-stream/neurips.pdf) · [Reproduce the tables and figures](paper/glyph-stream/) · [Change a notice](evidence/stream-v1/reading-table/) · [Read a PDF](evidence/stream-v1/page-search/)

<details>
<summary>Examples, screenshots and earlier readers</summary>

**[Read a page as glyphs](docs/glyph-page.md)** · [中文](docs/glyph-page.md#中文) · [Reopen a saved page and ask about a table](evidence/stream-v1/glyph-page/examples/) · [Inspect the marks that fooled the reader](evidence/stream-v1/glyph-page/examples/strip/screen.png)

[![The model reads a saved page of glyphs and answers a question about its table](evidence/stream-v1/glyph-page/examples/glyphs/screen.png)](evidence/stream-v1/glyph-page/examples/)

**[Run the reading table](docs/reading-table.md)** · [中文使用](docs/reading-table.md#中文) · [Change a notice and read the new answer](evidence/stream-v1/reading-table/) · [Question to page to answer](evidence/stream-v1/page-search/) · [What a change of spacing does](evidence/stream-v1/spacing-transfer/)

**[Open the glyph viewer](https://lachlan.lazying.art/EquiSymbol/marks.html)** · [Run the visual writer](evidence/stream-v1/visual-values/usage.md) · [中文使用](evidence/stream-v1/visual-values/usage.md#中文操作) · [What it gets right and wrong](evidence/stream-v1/reading-edition/)

Type a question or give the reader a picture, a glyph stream or token IDs. This [answer about 水](evidence/stream-v1/reading-edition/desk.md) contains two original historical forms. Collect the drawings in the browser, change their order and save the result as input to the model. The browser can edit 19 recorded answers offline. New inference runs locally on one GPU.

[![A real answer with oracle-bone and seal drawings from the atlas](evidence/stream-v1/reading-edition/samples/water.png)](https://lachlan.lazying.art/EquiSymbol/marks.html)

**[See how the model illustrated 山 and where it misread 水](evidence/stream-v1/open-library/browser/)** · [Download the two drawings as a stream](evidence/stream-v1/open-library/browser/drawings.eqg)

**[Read an answer back as a picture](evidence/stream-v1/visual-values/desk.md)** · [24 original browser replies](evidence/stream-v1/visual-values/desk.md#original-files) · [Reading and translation results](evidence/stream-v1/writing-span/) · [Faster repeated writing](evidence/stream-v1/shared-writing/)

The camera split a printed Chinese passage into 80 regions. We kept 这, 件 and 这 again. The model returned those crops and identified the first and third as repeated. It also confused a historical form of 水 with 火 after the captions were removed. [Inspect both outcomes](evidence/stream-v1/visual-values/desk.md).

[![A glyph stream made from three original crops followed by the model's words](evidence/stream-v1/visual-values/desk/selected-paragraph/sheet.png)](evidence/stream-v1/visual-values/desk/regions.png)

[Research article](paper/glyph-stream/nature.pdf) · [Technical preprint](paper/glyph-stream/neurips.pdf) · [Reproduce the tables and figures](paper/glyph-stream/) · [Read from text, glyphs or images](READING.md) · [Quote a short answer in its original glyphs](models/glyph-stream/visible-answer/)

**[Ask for a historical drawing on CPU](evidence/stream-v1/unavailable-forms/#run-locally)** · [中文使用](evidence/stream-v1/unavailable-forms/#中文使用) · [Original glyph](evidence/stream-v1/unavailable-forms/browser/returned-1180.png) · [Title error](evidence/stream-v1/unavailable-forms/browser/misread-1180.png)

请给我看“濼”的甲骨文。 The 3.10M reader sees this as a picture, opens the entry and returns the oracle bone drawing as both pixels and a glyph stream. A second question can request a picture missing from the book. The reader checks the missing captions too. On a separate structured [dictionary comparison](evidence/stream-v1/visual-quotation/), it answered **433 of 512** requests against 356 for a general writer with the same book. It quotes one field and cannot explain an origin in prose.

**[Read a photo and save the answer and original glyphs](evidence/stream-v1/answer-scene/#install)** · [中文使用方法](evidence/stream-v1/answer-scene/#中文使用方法) · [Browser screenshot](evidence/stream-v1/answer-scene/browser/screen-en-A.png)

The bilingual reader returns two images. On 4,525 English and Chinese questions, it located **2,562 exact answers** on the right part of the photograph. The earlier search located 1,773 with the same writer. Check both images. The reader can [spell MERCER](evidence/stream-v1/answer-scene/examples/mercer/answer.png) while [pointing at STREET](evidence/stream-v1/answer-scene/examples/mercer/evidence.png).

**[Compare the earlier reading desk](evidence/stream-v1/return-gaze/#install-on-one-gpu)** · [中文操作](evidence/stream-v1/return-gaze/#中文操作) · [Try the 36.4M reader on CPU](evidence/stream-v1/surround-reading/#try-it) · [Conversation guide](evidence/stream-v1/reading-desk/usage.md)

Which exit is shown for Li Yuen Street? The writer answers **C**. Its first look at the station directory points to **B**. Feeding the written glyphs back to a second visual network finds the [printed C](evidence/stream-v1/return-gaze/examples/en-C-returned.eqg). For Pedder Street the same change [loses a correct D](evidence/stream-v1/return-gaze/examples/en-D.png).

[![A live reading of a bilingual directory with both original cutouts](evidence/stream-v1/return-gaze/examples/en-C-cards.png)](evidence/stream-v1/return-gaze/examples/en-C.png)

[Central station, August 2022 and adaptations](evidence/stream-v1/printed-address/examples.md) © FAIWOODAS Shaumi, Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

On [1,584 questions](evidence/stream-v1/glyph-reentry/) about a printed word in a photograph, the 8B writer and the original locator spelled and located 840 words correctly. Looking back with the written glyphs and a new detector raised that to 1,190. With the same detector and just the location map, 1,106 succeeded. The desk uses the stronger reader.

**[Read a word on CPU](evidence/stream-v1/surround-reading/)**. A separate 36.4M model uses the features around each printed word to decide what to return. It gets 670 locations and spellings right together, compared with 617 for the [14.1M reader](evidence/stream-v1/word-binding/). Neither requires Qwen. The small model [reads Mercer Street](evidence/stream-v1/surround-reading/examples/mercer/answer.png), but on the same Li Yuen Street question shown above it [returns K](evidence/stream-v1/surround-reading/examples/en-C/answer.png).

**[Ask about a diagram](evidence/stream-v1/survey-reader/)** · [中文读图](evidence/stream-v1/survey-reader/#读图和写字) · [See the browser](evidence/stream-v1/survey-reader/browser/01-first.png)

On the [plant cell drawing](evidence/stream-v1/survey-reader/sources/plant.png), which of the two green labels on the left sits lower? With the question printed in Chinese the reader first wrote [Chloroplast](evidence/stream-v1/survey-reader/examples/14/first.png). At higher resolution it wrote [Vacuole](evidence/stream-v1/survey-reader/examples/14/detail.png). Extra detail still left it [counting four minima](evidence/stream-v1/survey-reader/examples/04/detail.png) where the blue curve has two. These examples come from 16 author-written interface checks.

Start with a question alone or bring a picture. A follow-up can refer to an earlier answer. Switch to a fresh question to keep only the page. On 32 infographics, all 96 independent answers retained the same glyphs and stops as a separate reader. [Download a question as glyphs](evidence/stream-v1/reading-desk/examples/question.eqg) · [Open its page](evidence/stream-v1/reading-desk/examples/table-first-page.png) · [Save the answer](evidence/stream-v1/reading-desk/examples/table-first.eqg)

[![One page with a question, a follow-up and a fresh reading](evidence/stream-v1/reading-desk/examples/tables.png)](evidence/stream-v1/reading-desk/)

To quote a drawing that has no name, the reader gives the marks [temporary letters](evidence/stream-v1/temporary-letters/) on a working copy and sends back the original pixels. Compare [two dispatch records](evidence/stream-v1/reading-desk/pages.md).

**[Try Sightline on one 24 GB GPU](evidence/stream-v1/shared-reader/#start-with-a-short-checkout)** · [Read the full research page](evidence/stream-v1/sightline/examples/table.png) · [Change one glyph](evidence/stream-v1/sightline/#one-change-to-a-page) · [中文操作](evidence/stream-v1/sightline/#直接输入或读一张图片)

Type a question or show it as ink. The reader below uses two images, a notice and a question. It writes the answer in glyphs that can become the next input. EquiSymbol supplies the optical reader, editable stream and feedback path. This edition uses Qwen3-VL-8B-Instruct for vision and language. [See what it gets wrong.](evidence/stream-v1/sightline/#what-the-model-gets-wrong)

[![Two pictures in, a glyph answer out. The reader identifies Tuesday from the workshop notice.](evidence/stream-v1/sightline/examples/calendar.png)](evidence/stream-v1/sightline/)

**[Read lettering in a real photograph](evidence/stream-v1/shared-reader/#read-words-in-a-photograph)** · [Trained weights and all comparisons](evidence/stream-v1/ink-prediction/) · [When six readings agree and fail](evidence/stream-v1/checked-answers/)

Among 5,000 questions about signs, packages and other photographed scenes, agreement with human answers rose from 75.12% to **77.52%** when the question was printed. Training only on the answers achieved 77.38%, and shuffling the glyph groups achieved 77.42%. The extra value of the glyph groups is uncertain. For a typed question the original weights led at **83.40%**. They remain the default.

**[Check where the answer is in the photograph](evidence/stream-v1/answer-region/)** · [Ask in Chinese](evidence/stream-v1/answer-region/browser/3-region.png) · [A right number beside the wrong pixels](evidence/stream-v1/answer-region/browser/4-region.png)

On 1,131 VizWiz questions the reader earned 77.67% answer agreement from print and 82.26% from typed questions. The new spatial output can be saved as a glyph and read again. In [this example](evidence/stream-v1/answer-region/browser/1-region.png) the answer is “spoon”. The selection includes much of the cup. Asking [what is visible in that selection](evidence/stream-v1/answer-region/browser/next.png) elicits “coffee”.

**[Show the historical forms of a character on a CPU](evidence/stream-v1/local-illustrations/usage.md)** · [Open a question image](evidence/stream-v1/local-illustrations/examples/sun/reverse/question.png) · [Save the answer as glyphs](evidence/stream-v1/local-illustrations/examples/sun/reverse/answer.eqg) · [中文说明](evidence/stream-v1/local-illustrations/#在自己的电脑上试)

[![A request about 水 answered with three original drawings and links to the sources](evidence/stream-v1/local-illustrations/examples/water/type.png)](evidence/stream-v1/local-illustrations/)

The small model reads the question and returns the drawings from a local edition of [Wikimedia Commons plates](evidence/stream-v1/local-illustrations/examples/readings.json). This is a familiar example. Across a [wider comparison](evidence/stream-v1/visible-subject/) it answered 213 of 512 available requests completely. It can also open the wrong page for a character the edition lacks.

A smaller [CPU reader](evidence/stream-v1/repeated-quotation/) can quote a page even when its spelling is wrong. In the example below, look at the zero in the room number. Both images are outputs. The first keeps the source ink. The second shows the reader's interpretation.

Original marks | Proposed spelling
---|---
[![Room 207 from the page](evidence/stream-v1/quote-or-silence/desk/notice/0-answer.png)](evidence/stream-v1/quote-or-silence/desk/notice/0-answer.eqg) | [![Room 2O7 with a capital O](evidence/stream-v1/quote-or-silence/desk/notice/0-spelling.png)](evidence/stream-v1/quote-or-silence/desk/notice/0-spelling.eqg)

This research checkpoint stays local. On 32 English and Chinese prints the same 64 replies took 15.04 seconds through serialization, against 92.88 with the previous cache on one CPU thread. [What a reader must remember](evidence/stream-v1/repeated-quotation/geometry.md) · [Why changing arithmetic units helps](evidence/stream-v1/optical-scale/)

**[Try the smaller page reader](evidence/stream-v1/reader-access/)** · [Small checkout](evidence/stream-v1/reader-access/#try-the-small-checkout) · [Original replies](evidence/stream-v1/reader-access/#four-notices-and-two-ways-to-read-each-question)

Select any mark from a reply and put it into the next question. On the page below the reader returned “gate 37”. With the assignments exchanged it returned “gate 12”. The highlighted area shows the strongest attention cell at one step and can miss the evidence.

[![Typed notice and the page reader’s actual glyph answer](evidence/stream-v1/reader-access/examples/page/page.png)](evidence/stream-v1/reader-access/)

**[Run the public reader](evidence/stream-v1/public-reader/)** · Type a question without uploading a file, or mix text, glyphs and pictures. Save the answer as a glyph stream and read it back. The public edition uses the original Qwen3-VL-2B-Instruct and the EquiSymbol line camera. The experiments below also use separately trained local models.

[![Translation shown as the original answer marks](evidence/stream-v1/public-reader/examples/typed-answer.png)](evidence/stream-v1/public-reader/examples/)

The public reader wrote these marks from an English request. Asked to read its own answer as a new page and find the time, it wrote **7:00**. [Open the actual conversation](evidence/stream-v1/public-reader/examples/again.png) · [Download the answer as glyphs](evidence/stream-v1/public-reader/examples/typed-answer.eqg) · [Inspect all 13 turns](evidence/stream-v1/public-reader/examples/).

**[Start with a sentence](evidence/stream-v1/visual-input/room/)** · [Read a picture as individual glyphs](evidence/stream-v1/print-reading/camera.md) · [Edit one glyph](evidence/stream-v1/visual-input/#what-changes-when-one-glyph-changes) · [Use the Python interface](evidence/stream-v1/visual-input/) · [Faster single replies](evidence/stream-v1/visual-replay/) · [Read a picture](evidence/stream-v1/visual-input/room/predict/camera.png) · [Ask about the last answer](evidence/stream-v1/visual-input/room/predict/answer-as-source.png) · [A failed explanation of 水](evidence/stream-v1/visual-input/room/predict/origin.png)

Type a question, open a glyph stream or show the reader a picture. The reply is a sequence of marks you can save and ask about again. The local writer uses Qwen3-VL-2B-Instruct. It can read the printed train time from its previous answer. Its account of the origin of 水 is unreliable.

**[Put pictures inside a sentence](evidence/stream-v1/mixed-reading/examples/)** · [A saved question](evidence/stream-v1/mixed-reading/examples/en-notes-input.eqg) · [Swap the two notes](evidence/stream-v1/mixed-reading/examples/en-reversed.png) · [487 illustrated questions](evidence/stream-v1/mixed-reading/)

The browser accepts ordinary writing, token files, glyph streams and pictures. The reader keeps a diagram at its own scale among the words. It answered 243 of 487 illustrated questions correctly, up from 176 with a larger picture of the complete question. In the [two-note example](evidence/stream-v1/mixed-reading/examples/en-notes.png) it named both cities in reverse order.

[![Typed English question and Chinese glyphs produced in a local browser](evidence/stream-v1/visual-input/room/predict/typed.png)](evidence/stream-v1/visual-input/room/)

[**Visual dialogue**](evidence/stream-v1/visual-dialogue/desk/) · [Change the pictured fact](evidence/stream-v1/visual-dialogue/desk/predict/rail-1.png) · [Try it locally](evidence/stream-v1/visual-dialogue/interface.md) · [Training and limits](evidence/stream-v1/visual-dialogue/)

The page asks you to follow two travellers. The question, also a picture, asks where Li Ming went. The trained writer answers 武汉. Exchange the destinations and it writes 苏州. You can save the resulting marks or read their text. The example uses a 6.23-million-parameter update to Qwen3-VL-2B-Instruct. On a larger assessment it answered both questions on 77 of 256 passage pages. Its Chinese-to-English translation score fell.

[Install the local reader](evidence/stream-v1/reader-kit/) · [Return a drawing and its caption](evidence/stream-v1/paired-ink/) · [Why a complete timeline is harder](evidence/stream-v1/script-history/)

The illustrated reader can send back the original pictures, including shapes that have no text code. A separate experimental reader bound a drawing to its caption in both requested orders on 326 of 512 question pairs from 64 new book scans. It also lost 25 correct drawing answers overall on 384 simpler questions, so the earlier reader remains available. When asked for an entire historical sequence, the previous writer often chose the correct drawings but placed them in the wrong order.

[**Ask with a drawing**](evidence/stream-v1/visual-anchor/) · [Original question](evidence/stream-v1/visual-anchor/examples/first/source.png) · [Browser answer](evidence/stream-v1/visual-anchor/examples/first.png) · [Change the order](evidence/stream-v1/visual-anchor/examples/reverse.png) · [A wrong answer](evidence/stream-v1/visual-anchor/examples/swap.png)

[![An oracle form in place of the subject](evidence/stream-v1/visual-anchor/examples/first/source.png)](evidence/stream-v1/visual-anchor/examples/first.png)

[![Bronze and seal forms, followed by the reading](evidence/stream-v1/visual-anchor/examples/first/answer.png)](evidence/stream-v1/visual-anchor/examples/first/desk.zip)

A reader can ask about a drawing without knowing how to type it. The model finds a pictured subject in a local atlas, reads the requested order and returns original pieces of the page. Its output can become the next input. Searching the whole question raised complete answers from 160 to 241 out of 256 on known pictures in a fixed layout. For ordinary print, [checking the whole heading](evidence/stream-v1/verified-heading/) recovered 434 of 512 character answers and 352 of 384 English word answers on a separate set.

The [illustrated dictionary reader](evidence/stream-v1/visual-library/) can also answer with strokes that have no standard text encoding. It reads the question, writes the headword, opens a local reference and returns particular parts of the page. It answered 305 of 512 character requests and 345 of 384 word requests with the exact sequence of source images. Supplying the correct page raised those counts to 492 and 367. [Using the private book edition](evidence/stream-v1/visual-library/interface.md) · [Inspect the source coverage](evidence/stream-v1/visual-library/characters.md)

[![The English and Chinese visual reader writes 武汉 from an uploaded railway note and a pictured question.](evidence/stream-v1/visual-dialogue/desk/predict/rail-0.png)](evidence/stream-v1/visual-dialogue/desk/)

**[Ask with two pictures](evidence/stream-v1/sight/)** · [First page](evidence/stream-v1/sight/first.png) · [Same question after a change](evidence/stream-v1/sight/second.png) · [A wrong answer](evidence/stream-v1/sight/wrong.png)

Give the local reader an image of a page and a photograph of a question. It selects original marks and returns a glyph stream you can save or read again. Change the destinations on this page and 李明’s answer changes from 武汉 to 苏州.

[![A Chinese question image and a page image with the chosen region highlighted. The answer shows the original print and the returned glyphs.](evidence/stream-v1/sight/first.png)](evidence/stream-v1/sight/)

[**Write an answer in glyphs**](evidence/stream-v1/ink-studio/) · [**Book desk**](evidence/stream-v1/visual-phrases/study/) · [Reading room](evidence/stream-v1/visual-phrases/reading-room.md) · [What the camera keeps](evidence/stream-v1/visual-phrases/theory.md) · [385 articles, two typefaces](evidence/stream-v1/visual-phrases/) · [When the same computation runs faster](evidence/stream-v1/visual-phrases/focused-result.md)

The [experimental writer](evidence/stream-v1/tied-writing/) can produce its own marks or carry a picture through to its answer. It gave two exact answers on [sixteen photographed questions](evidence/stream-v1/ink-studio/). The passage reader remains the stronger choice when the answer is printed on the page.

The 20.52-million-parameter phrase reader keeps a source image and a working sequence of marks. You can edit one mark, ask about the page and carry a selection directly into a new page. In a comparison on 770 questions it spelled 426 and 450 answers on two prints. Qwen3-VL-2B-Instruct spelled 298 and 291. The study covers passage selection. Accuracy was low on Chinese reviews and the full comparison missed its target for matching quality across every collection.

[![The phrase reader finds 小陈 in a printed Chinese paragraph. The answer appears as both the original image and a spelling.](evidence/stream-v1/visual-phrases/browser/river.png)](evidence/stream-v1/visual-phrases/reading-room.md)

In the [Book desk](evidence/stream-v1/visual-phrases/study/) you can open a page image, text, token IDs or a glyph stream. Replace one position with a drawing, preserve the original and reopen an answer as input. A [faster CPU implementation](evidence/stream-v1/visual-phrases/cpu/) cut the median warm pass over eight printings from 24.90 to 3.74 seconds with the same tested outputs.

[![Nine selected glyphs include an unencoded drawing in place of the letter e](evidence/stream-v1/visual-phrases/study/streams/selection.png)](evidence/stream-v1/visual-phrases/study/#a-drawing-inside-the-answer)

[Reopen this answer](evidence/stream-v1/visual-phrases/study/streams/selection.eqg) or [check the pixels without model weights](evidence/stream-v1/visual-phrases/study/#a-drawing-inside-the-answer). The reader kept the drawing when it selected the edited passage.

The [offline Book desk](evidence/stream-v1/desk-kit/) opens the same trained reader from one folder. Five fresh processes tested images, Chinese text, an unfamiliar drawing, a saved answer and a book lookup. The title reader found *water* but could not read the 1,513-mark article in one view. [Long paragraphs](evidence/stream-v1/overlap-reading/) are evaluated separately. The weights and private catalogue are local research assets.

[**Visual reader and writer 0.10**](evidence/stream-v1/visual-language/) · [One offline model, with original replies](evidence/stream-v1/one-model/) · [Reading scores by collection](evidence/stream-v1/visual-reading/) · [Actual translation output](evidence/stream-v1/visual-language/studio/ink.png)

[**Ask several questions about one page**](evidence/stream-v1/page-session/browser/) · [Chinese page](evidence/stream-v1/page-session/browser/river.png) · [A confident mistake](evidence/stream-v1/page-session/browser/coat.png)

[![Three questions point to different marks in a printed note. The original cuts and the working glyph stream can be inspected separately.](evidence/stream-v1/page-session/browser/letter.png)](evidence/stream-v1/page-session/browser/)

The version 0.10 model has 20.7 million learned parameters. It can quote a passage as pictures, take those pictures back as input and write a new reply. Spelling is optional. The printed and typed examples show useful selections, boundary errors and a fluent mistranslation. The linked guide describes the locally installed model and the limits of the current weights.

[How the visual model works](guides/framework.md) · [用字形流读写语言](guides/framework.zh.md) · [Read, write and train](guides/model.md) · [Edit a visual draft](guides/visual-drafts.md)

**[Install the visual language framework](evidence/stream-v1/ilm/distribution/) · [Supply an alphabet of pictures](evidence/stream-v1/ilm/distribution/readers/documents/alphabet/) · [Read, mask and edit one document](evidence/stream-v1/ilm/distribution/readers/documents/) · [Train on your own glyph streams](evidence/stream-v1/ilm/adapt/) · [Check the independent reading results](evidence/stream-v1/jepa/)**

Read a photograph, text, token IDs or a drawing with no character code. Edit the glyph stream and ask the reader to point into it, predict a covered representation or write a new strip of ink. The reader and free writer can disagree. The [installation test](evidence/stream-v1/ilm/distribution/#what-was-checked) keeps both outputs.

[Version 0.7.0](evidence/stream-v1/ilm/distribution/readers/documents/alphabet/relations/desk/pipeline/) accepts typed text, token pieces and photographs in the same call. Each selected mark can point back to the original. Replace a glyph, inspect its hidden state or pass the result on as an unlabelled picture. The [paired print study](evidence/stream-v1/page-encoder/writing/library/photographs/lines/context/) separates the effect of changing fonts from predicting hidden features. Its strongest typography gain still leaves a [boundary error](evidence/stream-v1/page-encoder/writing/library/photographs/lines/context/placement/) on Chinese questions.

[![A local visual reader shows the passage, selected answer, source pixels and measured rectangles](evidence/stream-v1/ilm/distribution/readers/documents/alphabet/relations/desk/pipeline/studio/print.png)](evidence/stream-v1/ilm/distribution/readers/documents/alphabet/relations/desk/pipeline/)

[Version 0.5.0](evidence/stream-v1/ilm/distribution/readers/documents/alphabet/relations/README.md) lets the writer take a prefix back as a picture. A separate choice record can distinguish two symbols printed with the same ink. The larger optional [print writer](evidence/stream-v1/page-encoder/writing/feedback/external/) finished 468 of 512 new translation requests when it saw its own printed output, up from 4 with raw ink feedback. It reproduced four reference translations exactly. The text assistant still had higher character overlap in every translation group.

</details>

## Explore a visual prediction

**[Try the local model](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry) · [试读中文](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=zh&sample=river) · [Use the browser API](evidence/stream-v1/jepa/inspect/) · [Python](evidence/stream-v1/ilm/) · [Train](evidence/stream-v1/ilm/adapt/)**

Feed a passage as a picture, typed text, tokens or a mixture of named and unnamed glyphs. The reader selects ink by address. Cover a few positions and compare its prediction of the question's effect with the change measured when those positions are visible. Both models in this page run locally.

[![English reading and the 64 predicted coordinates on a covered strip](evidence/stream-v1/jepa/inspect/ferry.png)](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry)

The pictured example succeeds. In the [Chinese example](evidence/stream-v1/jepa/inspect/river.png) the model answers a question about the place of departure with the season. Across [15 matched continuations](evidence/stream-v1/jepa/), predictive training improved one Chinese panel by 1.23 percentage points and failed the full cross-print test. The model below remains available for comparison.

**[Read a whole typeface](https://lachlan.lazying.art/EquiSymbol/type.html?lang=en&style=mono&key=glyphs) · [试读斜体字](https://lachlan.lazying.art/EquiSymbol/type.html?lang=zh&style=italic&key=analysis) · [Use your own pictures](evidence/stream-v1/ilm/book/address/style/set/portable/)**

Try the same word with and without extra examples of the print. A 13,476-byte map and a joint assignment recover 229 of 309 complete lowercase alphabets, up from 42 for the same map reading letters separately. The joint reader knows that different pictures should stand for different letters. Variable impressions can break that assumption.

## Read a passage as a stream of glyphs

**[试读繁体中文](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=zh&sample=traditional&compare=1) · [Try the English reader](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=en&sample=ferry&compare=1) · [Measurements and offline copy](evidence/stream-v1/page-encoder/glance/parallel/reader/)**

Drop in a picture or type a passage. The network answers by selecting a strip of the original glyphs. Edit a glyph, swap the two names or hide the question. Each of three 381,666-parameter readers can give a different answer. Try [the library's opening year](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=zh&sample=river&compare=1) to see two of them lose the first digit.

[![Three visual readers on the same traditional Chinese passage](evidence/stream-v1/page-encoder/glance/parallel/reader/traditional.png)](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=zh&sample=traditional&compare=1)

## One character through time

**[Try two typefaces](https://lachlan.lazying.art/EquiSymbol/print.html?lang=en&face=alternating&q=Show%20%E6%B0%B4%20in%20seal%20script%2C%20then%20bronze.) · [一个字的来路](https://lachlan.lazying.art/EquiSymbol/print.html?lang=zh&face=sans) · [Model and measurements](evidence/stream-v1/ancient/chronicle/)**

Ask for 水 in seal script and then bronze. Change the order, change the character, or draw a mark that has no keyboard equivalent. A 476,098-parameter reader selects positions in the question and pictures on the page. You can edit the glyphs and feed the answer back as images.

[![A request for two forms of 水 and the model's returned glyph stream](evidence/stream-v1/ancient/chronicle/reader/two-forms-en.png)](https://lachlan.lazying.art/EquiSymbol/forms.html?lang=en&q=Show%20%E6%B0%B4%20in%20seal%20script%2C%20then%20bronze.)

In the [two-typeface edition](evidence/stream-v1/ancient/chronicle/faces/), change the question typeface and inspect the two rows of glyphs. The model reads a shared print and returns your original mark. Choose **Save the offline reader** for a local copy. For a smaller download use the [single-typeface edition](https://lachlan.lazying.art/EquiSymbol/forms.html?lang=en).

The [offline atlas](evidence/stream-v1/ancient/chronicle/reader/) includes 3,476 [Commons drawings](https://commons.wikimedia.org/wiki/Commons:Ancient_Chinese_characters) under 1,628 headings. Pronunciations and English definitions come from [Unihan](https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip). The reader can choose a wrong entry or order. Visual neighbours for an unfamiliar shape are suggestions.

## Follow the ink through a book page

**[Open the old printed page](https://lachlan.lazying.art/EquiSymbol/book.html?lang=en&sample=leaf) · [Try a question](https://lachlan.lazying.art/EquiSymbol/book.html?lang=en) · [在线试读](https://lachlan.lazying.art/EquiSymbol/book.html)** · [Evidence and offline copy](evidence/stream-v1/page-encoder/scroll/book/)

Paste a page or type a passage. Inspect the cuts, edit a glyph and ask a question. The reader returns a strip of the original ink, even if the shape has no name in a character table. It can search an 8,192-cell stream in overlapping windows. It sometimes slices a word in half. On the old printed leaf below, you can inspect the cuts directly. Reading the historical text remains an open problem.

[![Vertical columns and editable cells on a page of Tsurezuregusa](evidence/stream-v1/page-encoder/scroll/book/leaf.png)](https://lachlan.lazying.art/EquiSymbol/book.html?lang=en&sample=leaf)

[Old Movable Type Dataset](https://codh.rois.ac.jp/omt/dataset/), Tarin Clanuwat, National Diet Library, ROIS-DS CODH, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The viewer displays a scaled page and crops.

## Read a passage in your browser

**[Open the visual reader](https://lachlan.lazying.art/EquiSymbol/reader.html?lang=en) · [在线试读](https://lachlan.lazying.art/EquiSymbol/reader.html)** · [Save the offline file](https://github.com/lachlanchen/EquiSymbol/raw/refs/heads/main/docs/reader.html) · [Review its errors and tests](evidence/stream-v1/page-encoder/glance/offline/)

Ask a question about text or a printed page. Select a cell to replace it with a drawing, then watch which strip the model returns. The answer keeps the source pixels, even when a drawing has no character code. The complete 2.36 MB page runs locally after loading. It also accepts EquiSymbol token IDs, UTF-8 bytes and saved glyph sheets.

[![A passage question, the returned ink and the exact three selected positions](evidence/stream-v1/page-encoder/glance/offline/en.png)](https://lachlan.lazying.art/EquiSymbol/reader.html?lang=en)

The [381,666-parameter reader](evidence/stream-v1/page-encoder/glance/) is an extractive model. It uses 0.94% of the parameters of our larger visual reader. That saving costs accuracy. On additional MLQA articles the smaller and larger models found 109 and 196 of 374 English answers, and 14 and 49 of 529 Chinese answers. The small reader always selects a span, including when it is wrong.

[Open the workstation editor](http://127.0.0.1:8180/excerpt?lang=en) · [工作站中文版](http://127.0.0.1:8180/excerpt?lang=zh) · [Compare edited and unedited pixels](evidence/stream-v1/page-encoder/glance/desk/)

## Read an answer as pictures

[Open the local writer](http://127.0.0.1:8180/write?example=qa) · [Run the editor and inspect the original captures](evidence/stream-v1/page-encoder/writing/browser/) · [Compare all language results](evidence/stream-v1/page-encoder/writing/)

Paste a picture between words, upload a printed page or type a passage. The writer can draw a mark or select original cells. You can export, replace and feed back a picture before a second model names it. In the example below the writer returned 小周. It also missed a request about the history of 山 and failed to finish the translation example. The local links require the research installation.

[![The writer returns two Chinese pictures from a passage about a photograph](evidence/stream-v1/page-encoder/writing/browser/qa_ink.png)](evidence/stream-v1/page-encoder/writing/browser/)

A [544,774-parameter writer](evidence/stream-v1/page-encoder/writing/whole-ink/) can also choose a complete printed mark or lift ink directly from the question or page. It answered 116 of 1,024 illustrated requests completely, compared with 21 for the compact [pixel pen](evidence/stream-v1/page-encoder/writing/reciprocal/) and 572 for the large visual writer. Its 37,729 stored pictures take 9.66 MB in addition to the learned weights. Translation remains unreliable. [Inspect the original correct and incorrect answers](evidence/stream-v1/page-encoder/writing/whole-ink/interface/) or [replay an edited picture](evidence/stream-v1/page-encoder/writing/reciprocal/interface/).

## Read a sign that might be missing from the alphabet

[Try an 801-picture album](models/glyph-stream/reading/stencils/) · [Measure the 8,004-parameter filter](evidence/stream-v1/ancient/recurrent/) · [Inspect missing entries](evidence/stream-v1/ancient/recurrent/missing/)

When a sign has no entry, the reader can return its original pixels. On the fixed two-print test the larger encoder matched both pictures for 727 of 801 represented signs. It gave a wrong identification to at least one print of four of 648 missing signs. The compact filter uses about 1/113 of the learned weights and was 3.32 times as fast through a single CPU return with a prepared full gallery. With missing signs its cautious rule recovered both prints for only 414 of 801 represented signs.

## Compare a drawing without giving it a name

[Open the local editor](http://127.0.0.1:8180/write?example=story&lang=en) · [Inspect, insert and save a cell](evidence/stream-v1/page-encoder/writing/browser/marks/) · [Training and results](evidence/stream-v1/heritage/oracle/eyes/)

Open a cell to save its pixels, place it in the question or pass an edited reply back to the visual writer. With the local historical collection installed, the same cell can retrieve a similar drawing. A separate button asks for a modern name. Either guess can be wrong. You can keep using the original picture with no spelling at all.

The 1.39-million-parameter eye learned relationships among historical drawings from the visual encoder of Qwen3-VL during training. It runs independently at inference. With up to five training examples per catalogue family it matched 4,191 of 4,869 screened HUST-OBC images, up from 4,125 without the teacher. It also matched 570 of 750 whose names lay outside its alphabet. These results measure matching. The original readings of unassigned signs remain open.

## Draw a missing glyph

[Open the editable canvas](http://127.0.0.1:8180/canvas?demo=english&lang=en) · [View all three original examples](evidence/stream-v1/page-encoder/interface/) · [Train the image model](evidence/stream-v1/page-encoder/)

The [39.69 million parameter visual model](evidence/stream-v1/page-encoder/) fills marked gaps in a stream of images. You can inspect each drawing before deciding whether to read it as a letter. In [384 development paragraphs](evidence/stream-v1/page-encoder/restoration/), the interpreter recovered 2,151 of 3,072 complete gaps, falling to 55 when we reversed the surrounding pictures. The photographed or typed page can also keep signs with no character code. The English example below worked. The two [Chinese examples](evidence/stream-v1/page-encoder/interface/) missed all three characters.

[![A local visual model paints a missing English letter before a separate readback](evidence/stream-v1/page-encoder/canvas/english.png)](evidence/stream-v1/page-encoder/interface/)

The same page encoder can [answer questions by selecting original pictures](evidence/stream-v1/page-encoder/questions/). On mixed printing it found 193 of 376 English answers, close to the native language reader's 196, and 68 of 650 Chinese answers, well below 146. When we inserted a new mark at the start of the selected answer and asked again, [31 of 32 came back with identical pixels](evidence/stream-v1/page-encoder/questions/interface/). In five additional languages it found just 16 of 530 answers.

### Print from the intermediate ink

A [standalone output layer](models/glyph-stream/impressions/) accepts a row of 16-pixel predictions and returns both the original pixels and a sharper drawing. Run the example below with the [CPU dependencies](requirements-stream.txt). You can replace the PNG with intermediate ink from another writer.

```bash
python -m radial.compact_glyphs --ink evidence/stream-v1/page-encoder/impressions/interface/examples/opaque/raw.png --packet --output my-prints
```

| Input | Printed result |
|---|---|
| <img height="48" src="evidence/stream-v1/page-encoder/impressions/interface/examples/opaque/raw.png" alt="Two unlabelled predicted glyphs"> | <img height="48" src="evidence/stream-v1/page-encoder/impressions/short/tail/package/opaque.png" alt="Two printed glyphs that read i and g"> |

The smaller layer uses 1.15 million parameters in place of 12.82 million. On [10,704 new masked positions](evidence/stream-v1/page-encoder/impressions/short/tail/) it recovered 5,646, compared with 5,655 for the larger layer. Total model parameters fell by 22.2%. Printing can make mistakes clearer too. Both layers turned the missing character in 甲□文 into 影.

## Keep the picture even when the code is missing

[Try the English question](http://127.0.0.1:8180/read?example=solar&pointer=glyphs) · [Try the Chinese question](http://127.0.0.1:8180/read?example=river&pointer=glyphs) · [Open a page with unencoded marks](http://127.0.0.1:8180/read?example=ink) · [Commands and original outputs](evidence/stream-v1/open-print/interface/)

The interactive links use a local running server. Type a passage, paste a picture or open an earlier reply. The model keeps each shape along with any proposed spelling. The answer below is the selected pair of original cells. The [full language scorer](evidence/stream-v1/open-print/interface/river-complete.png) selected too much of that sentence. The two questions are interface examples. See [the evaluation](evidence/stream-v1/visual-selection/attention/) for larger comparisons.

[![The Chinese question and its two original answer cells](evidence/stream-v1/open-print/interface/river-glyphs.png)](evidence/stream-v1/open-print/interface/)

The [automatic illustration detector](evidence/stream-v1/open-print/) recovered 134 of 150 original images in a new set of reflowed paragraphs. It missed 15 of 26 tightly neighbouring marks. A [larger test](evidence/stream-v1/open-print/neighbors/) found 80 of 153. Changing the spacing of the training examples recovered ten missed marks but lost ten others. Projecting every uncertain character to a picture would put false images on all 101 plain paragraphs. The raw cuts remain available in either case.

## Read the page as it was printed

[Try a bilingual page on a running desk](http://127.0.0.1:8180/read?example=paper&lang=en) or [read your own image on CPU](models/glyph-stream/flow/). Click a letter to find its original strokes. Download the reading, the unedited stream and a map between them. Learning where a word continues on the next line raised complete transcriptions from 9 to 281 on [578 clean and degraded page images](evidence/stream-v1/flow/). Our 79.52M model answered 91 of 192 English questions and 34 of 152 Chinese questions from the degraded pages.

[![An original page and the reading, linked by a selected character](evidence/stream-v1/flow/browser/page-view-en.png)](evidence/stream-v1/flow/)

## One stream for images, text and symbol codes

EquiSymbol can keep a drawing in a sentence even when the drawing has no character code. The model takes typed text, a scan or an editable stream of glyphs. The [local workspace](evidence/stream-v1/desk/README.md) exposes that stream at both ends. In a browser test we changed the drawing under a printed caption. The chart reader selected the same position and returned every pixel of the new drawing.

The [glyph reader](evidence/stream-v1/reading-layer/use.md) lets you change the model's input after it sees the strokes. In the browser, copying the observation at 月 onto 日 changes the reading of 日月山水 to 月月山水. The original pixels stay put. The same interface streams the writer's visual output before its feedback addresses are recovered.

[![The first character of 日月山水 with its four coordinates and 384-value observation](evidence/stream-v1/reading-layer/browser/reading.png)](evidence/stream-v1/reading-layer/use.md)

The [four-table readout](evidence/stream-v1/reading-layer/) uses 149 thousand weights in place of 6.72 million. Including the native language model, camera and fixed prototypes, the saving is 7.08%. On [English articles](evidence/stream-v1/reading-layer/transfer/) the assistant got 92 of 192 questions right from pre-separated print, matching typing. On damaged continuous pages the same layer got only 13, against 68 from the earlier camera.

The [visual layer](evidence/stream-v1/desk/reading-room/) exposes 128 learned features per picture alongside its original pixels. You can save an unnamed glyph, change its proposed reading and recover the original. [Download this example](evidence/stream-v1/desk/reading-room/drawing-layer.eqv) or [view the full workspace](evidence/stream-v1/desk/intervention.png).

[![An unencoded drawing inside a sentence, with its measured activations and uncertain reading](evidence/stream-v1/desk/reading-room/drawing-layer.png)](evidence/stream-v1/desk/reading-room/)

[![Three uncommon signs, two identical water forms and three visually identical letters](evidence/stream-v1/impressions/ink-only.png)](evidence/stream-v1/impressions/README.md)

In this [downloadable image stream](evidence/stream-v1/impressions/ink-only.eqg), the first three signs have unique readings in the installed typefaces. The last three look alike in Latin, Greek and Cyrillic. The reader preserves their pictures and shows the alternatives. This [outline layer](evidence/stream-v1/impressions/README.md) gives 94,976 previously escaped characters a reversible visible form, without adding learned weights.

[Open an ink-only answer](evidence/stream-v1/visible-law/sheets/) · [See the original seal image pass through the model](evidence/stream-v1/visible-law/return/) · [Try changing the next mark](evidence/stream-v1/visible-law/)

[![A page of pictures with no text transcription. Matching shapes need not be the same letter.](evidence/stream-v1/visible-law/sheets/grid.png)](evidence/stream-v1/visible-law/sheets/)

A [visual decoder](evidence/stream-v1/visible-law/) combines the probabilities of words that start with the same drawing. Each decision narrows the possible spellings. A picture from the source can also win. The reader can stop at the pictures, or recover ordinary text where a unique spelling is known. Downloaded pages need no fonts for their contents. A [browser replay](evidence/stream-v1/visible-law/sheets/browser.json) preserved all 1,243 marks, including 75 without an exact spelling, across nine responses.

### What the models can do

The [independent language model](evidence/stream-v1/assistant/) has 79,524,480 parameters. We [pretrained it from scratch](evidence/stream-v1/pretrain/) on two RTX 4090 D cards for 90,112 updates and 11.81 billion target tokens including repeated examples. Visual and task adapters have their own counts. The training libraries and this research build include private materials. The smaller [public model](#public-visual-language-model) runs in a browser.

* On [512 English and 512 Chinese reading questions](evidence/stream-v1/exams/) the independent model generated 233 and 108 exact answers. After swapping in another article, those counts fell to two and zero. Arithmetic remains weak.
* On [1,024 requests for historical writing](evidence/stream-v1/glyph-dialogue/) with the right article in view, the compact writer returned the head, pronunciation and two authentic images in order on 950. A separate model with our visual sensors and a frozen Qwen language backbone reached 1,015. All 256 families had appeared in the compact writer’s earlier training. Choosing the article is a separate problem.
* On [256 unlabelled images](evidence/stream-v1/heritage/open/lookup/) of familiar characters, the reader opened 144 articles. Of those, 135 were correct and nine were wrong. For the remaining 112 inputs it kept the drawings without assigning articles.
* A [quotation experiment](evidence/stream-v1/excerpts/) improved complete, illustrated answers from 194 to 713 of 1,280. It also hurt performance on the earlier picture-order task. We keep the two trained states separate.

The [compressed character table](evidence/stream-v1/handwriting/recognition/path/) shrank from 12.78 MB to 1.25 MB. The reader package shrank from 19.47 MB to 7.94 MB. Shared dictionaries account for this gain. Equal distances between symbol codes alone do not imply fewer model parameters.

**[Edit a glyph and send the pixels back](evidence/stream-v1/pixels/README.md)** · [Passage selection](evidence/stream-v1/focus/bindings/README.md) · [Image reader](models/glyph-stream/) · [Training design](evidence/stream-v1/corpus-plan.md) · [Parameters and equal distances](evidence/stream-v1/symbol/README.md) · [Book and glyph sources](evidence/stream-v1/shelf/README.md) · [Scanned forms](evidence/stream-v1/forms/README.md)

On pages of historical Hán-Nôm print, the [page reader](evidence/stream-v1/ancient/manuscripts/context/) returned both neighboring signs in their original ink for **705 of 888** cross-page queries. The matching cue came from a different scan. In the [browser](evidence/stream-v1/ancient/manuscripts/context/reuse/) you can view, edit and reuse the intermediate weights and export the answer as an image, even without a transcription. Reusing the same page's optical features made 141 CPU requests 3.67 times faster in total.

On the same 112 pages, [learning to recognize the printed impressions](evidence/stream-v1/ancient/manuscripts/reading/adaptation/) raised correct readings from **13,132 to 17,032 of 22,032 signs**. Every original crop remains visible, including the signs beyond the alphabet. Open a whole page to export a reusable glyph stream and a self-contained reader. The [current display rule](evidence/stream-v1/ancient/manuscripts/reading/adaptation/confidence/) showed 12,869 names of which 12,457 were correct. You can hide every name and keep the pictures.

[Search a page without a transcription](evidence/stream-v1/ancient/manuscripts/concordance/) uses a drawing from another scan to find zero, one or many occurrences. It recovered the complete set on **1,888 of 2,660** requests. It returned false matches on 173 of the 888 searches for an absent sign. The [workstation reader](http://127.0.0.1:8180/pages) can export every hit as original pixels.

On [512 questions about the history of a Chinese character](evidence/stream-v1/illustrated/referents/insertion/retention/), a revised reader improved from 365 to 424 replies with the right character, tone and two original drawings in order. The families had appeared in earlier studies. English word retrieval fell from 119 to 112 out of 128, so the new reader remains experimental. The pictures and citations can be inspected separately from the interpretation.

## Public visual language model

EquiSymbol Native trains its own 21.05-million-parameter backbone from scratch. The same model reads text and pictures, generates a token sequence and predicts an ink tile at each step. Its training pool includes 339 million Chinese and English pretraining tokens plus supervised visual and language tasks. The public chat downloads the native checkpoint and generates answers on your device. [Model, commands and measurements](models/native-glyph/README.md) · [Chat in your browser with the trained weights](https://lachlan.lazying.art/EquiSymbol/chat/) · [Python notebook](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Native.ipynb)

The public checkpoint has 265,386 cumulative updates. Its last 15,042 updates trained the top four decoder blocks on passage questions and rehearsed dialogue, translation, images and general text. On a new panel of 32 articles per language, exact answers rose from **5 to 14 of 64 in English** and **4 to 7 of 64 in Chinese**. The English gain was 14.1 percentage points (paired 95% interval 6.3–21.9). The Chinese interval included zero, and 27 of the 32 Chinese documents came from a judicial reading corpus. Exchanging the passages gave zero exact answers in each language. All 11 retention criteria passed. [Model card](models/native-glyph/README.md) · [Paired results](evidence/native-grounded-v1/reading/result.json) · [Training and release decision](evidence/native-grounded-v1/decision.json)

In the browser, the model read a passage about Tesla and answered “a telephone repeater or amplifier.” It also answered “2004年” when asked which country's snacks a shop sells. These are the first source-dependent gain and first Chinese miss in the earlier diagnostic panel. The checkpoint still scored 0/100 on free arithmetic questions and gave 0/16 complete answers about intact pictured dictionary entries. [Actual browser replies](evidence/native-grounded-v1/public-reading/result.json) · [General benchmarks](evidence/native-grounded-v1/general/summary.json) · [Pictured entries and retention](evidence/native-grounded-v1/retention/result.json)

[![EquiSymbol Native reading the Tesla passage and generating its answer and glyphs](evidence/native-grounded-v1/public-reading/en-gain.png)](https://lachlan.lazying.art/EquiSymbol/chat/)

[Nature-style manuscript](paper/visual-language/nature.pdf) · [NeurIPS-style manuscript](paper/visual-language/neurips.pdf)

## Historical glyph models and pretrained-backbone comparisons

**[Try the historical glyph model in your browser](https://lachlan.lazying.art/EquiSymbol/glyphs/)** · [Chat with text or images on your own Colab runtime](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Native.ipynb)

Type a character or upload modern ink. The browser draws six historical forms with a trained 877,910-parameter model. Compare its predictions with actual catalogue specimens underneath, then open the source page to inspect the evidence. On 128 reserved families, the compact head scored 0.260 ink overlap versus 0.261 for the 2.39M-parameter head. [Measurements and limitations](references/historical-glyph.md) [Explore the sourced component links for 清](https://lachlan.lazying.art/EquiSymbol/glyphs/?char=清)

In a separate Qwen-backbone experiment, the pictured formation reader explains the roles stated in the book and lists the script categories shown. With natural questions it answered both fields on 16 of 24 new phonetic compounds, up from seven, and retained 29 of 44 on the earlier question. [Trial, output examples and prior exposure](references/formation-views-result.md) · [Book sources and paper comparisons](references/paired-views-sources.md)

[![Live formation reader answering about 遞, with its predicted ink](evidence/multimodal/historical-glyph/natural-formation/hit-desk.png)](references/formation-views-result.md)

The optional bilingual reader learned from 803 pictured entries. On 24 different characters it returned the complete Shuowen wording and a listed English gloss for nine, up from zero with the previous chat. In the capture below it reads 雀 and gives *sparrow*. It misread one character in the opening for 絡. The public browser runs the glyph head; the full chat runs on your own GPU or CPU. [Paired replies](references/historical-glyph.md#bilingual-dictionary-reading)

[![Working visual chat reading the pictured entry for 雀, with historical forms and the generated bilingual reply](evidence/multimodal/historical-glyph/bilingual/browser.png)](https://lachlan.lazying.art/EquiSymbol/glyphs/?char=雀)

## Multimodal chat and continual training

An experiment training only the image connection and a separate glyph painter updated **1.11 million parameters** on one RTX 4090 D. On further held questions it increased correct pictured arithmetic from 62 to 80 of 96 and complete timetable conversations from two to 13 of 31, relative to the previous adapter. The original pretrained model solved 88 of the 96 arithmetic questions. [Weights, example questions and full comparison](references/vision-bridge-learning.md)

On a further 160 pictured arithmetic questions the learned visual strength answered 141 correctly, compared with 142 for the original backbone. On 28 two-turn timetable conversations it completed 10 against 0 for the backbone. A 626-parameter decision chooses the strength of four image connections. The evaluation covers familiar document formats. [Actual replies and comparison](references/vision-bridge-learning.md#choosing-the-visual-weight-from-the-page)

The character reader was trained on one RTX 4090 D with complete dictionary pages and copies with their explanations removed. On 48 previously reserved heads, it gave both a correct explanation and an appropriate missing-evidence answer on 25, up from 16. For 顀 it read 頁 as the meaning component and 隹 as the sound component, and named the three script categories on the page. [Uploadable pages and paired results](references/character-document-chat.md) · [Recorded browser replies](evidence/character-reader-practice/desk/gain/replay.json)

[Open adaptive document chat on lachlanserver](http://127.0.0.1:8182/?model=adaptive) · [Try it in a Colab runtime](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Vision_Chat.ipynb) · [First held timetable, including both errors](evidence/learned-visual-strength-v1/desk/result.json)

[![The adaptive model reads two prices from the first reserved table and subtracts them in the workstation chat](evidence/learned-visual-strength-v1/desk/arithmetic.png)](evidence/learned-visual-strength-v1/desk/arithmetic.json)

The earlier visual-chat comparison used a Qwen3-VL-2B backbone. Text-only conversations retain its original language generation. Attaching an image activates a visual update trained on pictured reading, dialogue, schedules and tables. On 48 additional Chinese passages it answered 22 questions exactly, versus 17 for the original backbone. At a 512-token limit it answered both turns correctly on 6/32 unseen bus routes. It lost accuracy on pictured arithmetic, with 69/120 correct against 107/120 for stock. [Open the chat on lachlanserver](http://127.0.0.1:8182/?model=visual) · [Run the notebook](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Vision_Chat.ipynb) · [Full evaluation, including errors](references/visual-residual-serving.md)

The chat below shows the first route selected from the successful short-budget cases. Given a seven-minute boarding margin, changing the arrival time from 19:18 to 19:48 changes the earliest usable departure from 19:53 to 20:23. Both replies were freely generated in the browser. [Inspect the original timetable](evidence/visual-residual-v1/desk/source.png)

[![Actual two-turn chat about the pictured MBTA route 70 timetable](evidence/visual-residual-v1/desk/conversation.png)](evidence/visual-residual-v1/desk/result.json)

An earlier Qwen-based decoder trained on a mixture drawn from 991,511 eligible records from translation, dialogue, pictured reading, historical dictionaries, charts, science and books. The workstation serves the development-selected checkpoint in a separate preview. [Training method, screenshot and evaluation](research/long-vision-training.md) · [Open the preview on lachlanserver](http://127.0.0.1:8182/?model=training)
On a pictured 休 entry, update 3,000 recovered the head and the clause “从人依木”. On 32 reserved heads it gave both fields on two intact pages. The screenshot shows the actual response. [Checkpoint and paired results](research/long-vision-training.md#first-checkpoint-after-adding-the-formation-clauses)

[![The step-3,000 model reads the 休 entry in the workstation chat](evidence/multimodal/long-vision/pictured-result.png)](research/long-vision-training.md#first-checkpoint-after-adding-the-formation-clauses)



The earlier adaptation study trained an update to a bilingual Qwen3-VL decoder on one GPU. A trainable projection reads the shapes of wordpieces, and a second head predicts a small image before each new token is chosen. The local chat accepts your own text and images. Each reply can display the probabilities assigned to its actual tokens and, for a trained adapter, the raw predicted ink. [Chat and training instructions](references/vision-chat.md) · [Architecture](research/vision-continual.md) · [Sources and references](references/training-materials.md)

A page-reading update trained on 3,072 natural questions increased exact answers from 58 to 99 out of 128 on 64 held articles. Complete first answers changed from 56 to 57 of 64 in a masked model assessment. [Reading results and real two-turn chat](references/paired-page-reading.md)

In an earlier comparison on 32 Chinese articles, the updated chat answered the correct page exactly and acknowledged an unrelated page on 13 questions, up from six. Both versions answered 14 matching pages exactly. [Paired results and live example](references/grounded-page-training.md)

On 24 reserved Chinese character families, a masked model reader credited 11 complete explanations when the model saw the matching dictionary entry and zero with an exchanged entry. Deterministic training reproduced eight full optimizer updates while reducing peak GPU allocation from 5.88 to 5.20 GB. The packed updates took 1.60 times as long. [Book questions and actual responses](references/formation-reading.md) · [Training measurements](evidence/multimodal/deterministic-storage/result.json)

[Nature-style manuscript](paper/visual-language/nature.pdf) · [NeurIPS-style manuscript](paper/visual-language/neurips.pdf) · [Weights and measured capabilities](models/vision-chat/README.md)

## Earlier browser story experiment

Give the compact story model an English opening line. The browser downloads the trained weights, samples the next words on your device and displays the probability of each symbol group. Change the seed to hear another ending.

**[Open the story desk](https://lachlan.lazying.art/EquiSymbol/)** · [Results, costs and limitations](references/full-stories.md)

[![View the trained model](evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**Single-GPU story results** · bits / UTF-8 byte ↓

| Model | English stories (512) | Wikipedia prefixes (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Tied flat, same blocks | 0.443 | 3.770 |
| Tied flat, matched size | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[Full study](references/full-stories.md) · [PDF](paper/equisymbol-stories.pdf)

## Earlier whole-model compression results

[Run EquiSymbol Micro in your browser](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [Research report](paper/tenfold.pdf) · [Try record reading](https://lachlan.lazying.art/EquiSymbol/records/) · [English results](references/tenfold.md) · [中文结果](references/tenfold.zh.md)

The independently trained micro backbone stores 1,030,752 parameters (10.23× fewer than the 10.54M reference). On 512 new stories it uses 0.6443 bits per UTF-8 byte versus 0.4619 for the reference. Its registered joint near-parity criterion **failed**. The [6.14M MiniMind dialogue control](models/minimind-factored/README.md) has separate bilingual recovery, free-answer and external-reading results.

## How the model works

EquiSymbol gives a finite alphabet an equidistant identity code and a uniform neutral distribution. A causal Transformer learns nonuniform probabilities from context. Our compact heads factor a prediction into group and local choices. A tied flat softmax receives the same training examples on the same GPU.

## Experiments

The single-GPU story study compares English continuations against the matched traditional head and open Qwen3-0.6B. Each model is scored on the same UTF-8 text. The earlier Wikipedia and Python studies include three seeds. The passage-reading adapter uses a frozen Qwen backbone.

[TinyStories](evidence/extended/result.json) · [WikiText-2 / Python](paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](references/radial-results.zh.md)

## Run on your CPU

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

The full-size CPU model reuses attention keys and values while generating. On 16 story prompts, median request time fell from 3.09 seconds to 0.59 seconds. Both decoders produced the same 1,022 tokens and stop decisions. Use `--decoder full` to run the original path. [Timing, memory and window limits](references/continuation-efficiency.md)

## Theory and sources

[PDF](paper/radial-proofs.pdf) · [ChatGPT](references/conversation.md) · [Archives](references/materials.md) · [API](references/rerun.md) · [CITATION.cff](CITATION.cff)

```bibtex
@software{chen_equisymbol,
  author = {Chen, Rongzhou},
  title = {EquiSymbol},
  url = {https://github.com/lachlanchen/EquiSymbol}
}
```

<!-- support:start -->
[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
<!-- support:end -->
