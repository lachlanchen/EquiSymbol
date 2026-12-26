# Teach the visual reader with your pages

A lesson pairs a question with the answer you want the reader to write. A photograph, a scan or a second strip of glyphs can accompany the question. The trainer sees the page image and the printed question. It learns which glyph groups from the existing visual alphabet should come next. The large vision and language model stays frozen. You can discard your checkpoint and use the original reader again.

## Install

Use the [one-GPU installation](language.md#start-on-one-gpu) with **`ilm-lessons-files.txt`** in place of `ilm-language-files.txt`. In an existing sparse language checkout, update the file list before training.

```bash
git show HEAD:ilm-lessons-files.txt | git sparse-checkout set --no-cone --stdin
python -m equisymbol.setup_sightline
python -m equisymbol.learn_pages train --help
```

Run from the project root. The backbone is [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct). Setup can reuse the same checkpoint as the ordinary reader. The separate `--folder PATH` option points to a local snapshot. The lesson trainer requires no saved research activations or answer tables.

## Make a lesson file

Write one JSON object per line in UTF-8. The following lines illustrate the input format. For the third line, supply a real scan containing the stated value and keep it under `.local/lessons/pages/`. Replace the example rows with reviewed answers from your own material.

```json
{"question":"Translate to English. 他走进了森林。","answer":"He walked into the forest."}
{"question":"谁关了窗？","page":"小王在看书，小李把窗户关上了。","answer":"小李"}
{"question":"How many tickets were sold on Friday?","page_file":"pages/weekly.png","answer":"341"}
```

* Use `question` or `question_file`. Add either `page` or `page_file` when there is a second input. Strings become printed glyphs. A file can be an image or a saved EQG glyph stream. The reader locates marks and retains the remaining page ink automatically.
* Use `answer` for a transcription. You can also use `answer_file` for a verified EQG stream that reads back as text. A drawing outside the alphabet is valid input. It cannot teach an unidentified symbol as a textual answer. The target must use 1–47 content actions plus the end decision. One action may cover a piece of a character or several characters.
* Use relative paths inside the lesson directory. The limits are 64 KiB per line and 32 MiB per file. The trainer checks the content again while reading.
* Reserve entire documents for evaluation before writing lessons. Ask two different questions per page and change the page while holding the question fixed. Check both the answer and where it came from. A reduction in training loss does not establish an improvement on new pages.

## Fit and ask

Create the directory with `mkdir -p .local/lessons/pages`. Save the lesson file as `.local/lessons/lessons.jsonl`. Use new output paths. Keep lessons, answers, checkpoints and their receipts private if they contain sensitive material.

```bash
python -m equisymbol.learn_pages train .local/lessons/lessons.jsonl .local/lessons/course --every 32
python -m equisymbol.learn_pages ask .local/lessons/course 'How many tickets were sold on Friday?' .local/lessons/reply --page .local/lessons/unseen.png
python -m equisymbol.learn_pages ask .local/lessons/course 'Translate to English. 早上好。' .local/lessons/translation
```

Use `--file` when the question argument is an image or EQG path. Use `--device 1` for the second GPU on a two-card machine. Each command runs one copy. The reply directory includes the actual answer stream, its displayed image and the saved inputs. Check the stop and the text in the command output. Keep `answer.eqg` to feed the returned strokes back into the reader.

## Add data or recover

The trainer reads the file once in order, eight examples per update with a shorter last batch when necessary. To add new corrections, pass the previous completed checkpoint to `--resume`. To finish an interrupted job, use the original file with `--recover` and an incomplete checkpoint that exists. For example, step 32 is saved only if training continued past that boundary.

```bash
python -m equisymbol.learn_pages train .local/lessons/more.jsonl .local/lessons/next --resume .local/lessons/course
# Alternative for an interrupted first course
python -m equisymbol.learn_pages train .local/lessons/lessons.jsonl .local/lessons/recovered --recover .local/lessons/course-step-32
```

Both options restore the optimizer state. Recovery also checks the previous file's ordered content and skips exactly the completed batches. Keep `fit.json`, `weights.safetensors` and `adam.safetensors` together for continued training. Inference needs the first two files and the shared model. To verify the local checkpoint at load time, pass the SHA-256 of `fit.json` to `ask --pin`.

## Compare the checkpoint in your browser

Use a complete checkout, or select the slightly larger browser list in your sparse checkout. Run one server after training finishes.

```bash
git show HEAD:ilm-classroom-files.txt | git sparse-checkout set --no-cone --stdin
python -m equisymbol.lesson_room .local/lessons/course
```

Open the printed loopback address on the same computer. The **Local lessons** writer shows the first eight digits of the weights digest. Type a question with or without a page. To compare on the same image, open **Options**, change **Writer** to **Original**, and ask again. Switching readers starts a fresh history. A local follow-up can reuse the conversation while the same checkpoint remains loaded. Start a new server to load a different checkpoint. The browser cannot open a checkpoint path or start a training job. Stop the server with Ctrl+C.

## Use from Python

```python
from pathlib import Path
from equisymbol.language import open_model
from equisymbol.learn_pages import personal

with open_model() as model:
    with personal(model, Path(".local/lessons/course")) as reader:
        reply = reader.ask("What is the total?", page=Path(".local/lessons/unseen.png"))
        reply.save(Path(".local/lessons/total"))
        print(reply.text, reply.stop)
    print(model.ask("Write this answer in Chinese.", page=reply).text)
```

Close the local reader before using the ordinary model in the same process. The second question reads the visible marks of the first reply. Neither the original page nor a hidden transcript accompanies them.

## What changes

Ten rotations in the language model store 81,920 adjustable numbers. Each update limits how far each map moves from the released Plane reader. [The derivation and Lean proof](../evidence/stream-v1/local-lessons/theory.md) establish a bound at one layer for a fixed input. Changing several layers may still change answers on older tasks. Keep a separate set of older questions and check them before replacing a working fit.

The [isolated installation check](../evidence/stream-v1/local-lessons/checkout.json) used 511 project files (384 MB) and a shared 17.55 GB backbone snapshot. It verified the physical alphabet, both command interfaces and restoration from the two inference files. These sizes describe files on disk.

## 中文

[安装单卡阅读器](language.md#start-on-one-gpu)时，把文件清单换成 `ilm-lessons-files.txt`。在 `.local/lessons/lessons.jsonl` 中每行写一个问题和一份核对过的答案。输入可以直接打字，也可以用 `question_file` 或 `page_file` 指向图片或保存的字形流。模型会自动找出笔画区域。只输入文字时也可以直接提问。

安装浏览器版时选择 `ilm-classroom-files.txt`，用 `python -m equisymbol.lesson_room .local/lessons/course` 打开已完成的课程。在同一张图片上切换“本地课程”和“原始主干”，就能直接对照两次回答。切换模型后，对话历史也会重新开始。

用 `train` 训练后，`ask` 会保存实际输出的字形流和显示图。需要增加新材料时，用 `--resume` 接上已完成的训练。中途中断时，用同一份原始课程和 `--recover` 从已保存的中间步骤继续。请把整份文档留作测试，核对新页面上的回答，也要复查以前能答对的问题。
