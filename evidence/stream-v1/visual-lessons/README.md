# Continue training from pictures and questions

[Training command](../../../equisymbol/train_sightline.py) · [Loss and derivatives](../../../equisymbol/visual_dialogue/lesson.py) · [Reader](../shared-reader/) · [Chart and photograph study](protocol.md) · [Matched score comparison](power.md) · [中文](#用自己的图文继续训练)

A local collection can contain a diagram with a printed question, a passage with a typed question, or a question on its own. The learner changes the same set of matrices in the last ten language blocks throughout the collection. It freezes the 8B visual and language backbone. The reader writes to its usual glyph stream.

## Installation

Use the [single-card environment](../shared-reader/#start-with-a-short-checkout) with revision `d044a94dca3aacddc1e0466c810eeb699c69d1c4` or a later release that includes `train_sightline`. The earlier checkout in the reader guide predates this command. For the small checkout, use the revision above when you set `rev` in those instructions. After installing, verify the files with `python -m equisymbol.setup_sightline --check`. Supply `--folder` with the existing backbone directory to use a local installation outside the usual cache. Close the browser model before a fit. It holds the same GPU lease.

## Prepare one collection

Put images and a UTF-8 file called `questions.jsonl` in the same folder. Use relative file names. Write one JSON object per line. The lines below illustrate the format. Replace the file names, questions and answers with your own material. Reserve entire documents and drawings for evaluation before preparing this file.

```json
{"page":"report.png","question":"Which quarter had the highest return?","answer":"Q3","phrase":true}
{"page_text":"研讨会改到星期五上午十点。","question":"会议改到了哪一天？","answer":"星期五"}
{"page":"sign.jpg","question_image":"card.png","question":"Where is the exit?","answer":"Left"}
{"question":"Translate 书 into English.","answer":"book"}
```

* The question needs a faithful text version for teaching. If you supply `question_image`, the learner sees that picture in the student pass. Without it, the system typesets the question. The picture can be a photographed question or a saved `.eqg` strip. The teacher receives the typed words.
* Use at most one of `page` and `page_text`. A file can contain a photograph or an existing glyph packet. The model reconstructs the original page from the marks and their positions. Both passes receive the same page.
* `phrase` appends the [standard short-answer instruction](../../../equisymbol/visual_dialogue/shared_reader.py) to both forms. Use it with a page and a question to typeset. For a pictured question, supply the whole instruction in both the picture and the transcription.
* Replace `answer` with `"answer_glyphs":"verified.eqg"` to teach a reviewed answer saved by the reader. The alphabet must recover its exact spelling. The training limit is 63 content decisions and an end decision. An unfamiliar drawing can travel in the input even when there is no learned spelling for that shape in free output.

## Fit and read

```sh
python -m equisymbol.train_sightline check private/questions.jsonl
python -m equisymbol.train_sightline fit private/questions.jsonl private/model-1 --every 4
python -m equisymbol.train_sightline read private/model-1 \
  --photo --sight --phrase --page private/new-report.png \
  --text 'Which quarter had the highest return?' --out private/new-answer
python -m equisymbol.train_sightline serve private/model-1
```

The check indexes the records, hashes every referenced file and decodes saved packets. Image projection, spelling and length checks also run as each example enters the model. The default training pass shuffles once, accumulates 16 answers per update, and caps the learning rate at 0.000025. Each answer gets an equal vote. Within it every next decision, including the end, gets the same weight. The learner computes the reference on demand and keeps no archive of the backbone activations. The [visual prefix objective](../ink-prediction/protocol.md) compares predicted beginnings of length one, two and four and the full next action. Only completed earlier symbols enter the causal history.

The model writes `answer.eqg`, `decisions.eqg`, PNG previews and a record of the stop. Inspect both the actual result and the command that produced it. Compare new questions with the [unchanged reader](../shared-reader/). For pictured input, leave `--sight` enabled. For a page-free question, omit the page, photo and phrase options. The browser binds to loopback and prints its local address. Stop it with Ctrl+C.

## Choose a training score

The default `--score affinity` matches the [paired reader study](../ink-prediction/). The optional `--score power` uses a [proper score for visible prefixes](../fair-ink/geometry.md). These objectives can differ over whether a reply should stop, even with an ideal teacher. Both train the same matrices and use the same inference procedure. Keep the score fixed on resume. Their raw losses have different scales. Evaluate the actual answers on separate documents.

## Resume or add material

```sh
# Restore a committed optimizer state after an interruption.
python -m equisymbol.train_sightline fit private/questions.jsonl private/model-1 --resume --every 4
# Start a new pass with the completed matrices and a fresh optimizer.
python -m equisymbol.train_sightline fit private/more.jsonl private/model-2 --start private/model-1
```

A resume requires an unfinished run with a complete checkpoint. Keep the same collection, starting model, seed, batch, learning rate, software and device type. A change to any training line, picture or packet changes its identity. Work after the last saved step will be repeated. `--pause N` saves after step N and exits. Use a positive N below the final step. If the first step never completed, correct the error and train in a new folder.

For inference, take `fit.json` and `reader.safetensors` together and supply the same original backbone. Keep `checkpoint.json` and its optimizer file local. A derived model or its metadata can reveal information about the training set. Review redistribution rights and privacy before sharing anything. A successful fit measures execution. Compare untouched pages and older capabilities to judge quality.

## 用自己的图文继续训练

一行写一个问题。默认训练使用 `--score affinity`，也可以用 `--score power` 让同一字形前缀下的多种合理答案按出现频率参与评分。两者的损失数值不能直接比较。网页截图、书页照片、排印文字和保存的字形流都能作为输入。提供问题照片时，训练阶段还要有对应的文字，让同一模型在更容易读的条件下给出参考分布。回答时可以只给图片。答案会先写成字形流，再尝试还原文字。模型可以接收字表外的图形，自由书写仍受输出字表限制。

用 `fit` 训练一遍，用 `read` 测试没看过的新资料，用 `serve` 打开本机网页。中断后用 `--resume` 接续原任务。加入新书时，用 `--start` 指向上次完成的模型并另存结果。留出整页和整本书检查迁移，同时比较原来的能力有没有退步。
