# Teach the reader to find a quotation

Use this tool for questions with a continuous answer in the supplied passage. It returns both the reader’s proposed glyphs and the matching marks from the page. It always selects something on a page it can read, even if the answer is absent. For calculations, a reader that can decline, or questions about an earlier reply, start with [Visual Reader](reading.md).

On the training workstation, right-click **EquiSymbol Visual Reader** and choose **Find a quotation in an English privacy notice** (从英文隐私声明中摘录原文). This opens the smaller update we trained on 13,463 lessons. A normal launch still opens the bilingual reader. The local command `tools/ilm-menu --glyphs --notices` adds the action if the trained assets are present. `ilm-course` is also available on the workstation’s command path.

## Try both questions

[![A saved reading of the example note](../evidence/stream-v1/notice-lessons/examples/note-1-photo-desktop.png)](../evidence/stream-v1/notice-lessons/examples/note-1-photo-desktop.png)

On the training workstation run these commands from the EquiSymbol project directory. The repository includes the trainer, checks and original examples. The frozen bilingual base, the lessons from privacy notices and the fitted updates are local. A new clone alone cannot run this example.

```bash
model=.local/stream-v1/notice-lessons/small
sha=bc288f40ed25c3dda905670822016611c472d051a103954312a184e1a1308646
tools/ilm-course check "$model" --pin "$sha"
tools/ilm-course open "$model" --pin "$sha"
```

The course appears under **Research only · My course · Find a quotation**. Type the note below or use [its glyph stream](../evidence/stream-v1/notice-lessons/examples/note-1-text/page.eqg). You can supply a second picture for the question. The reader finds the marks without a hand-drawn box. In the page view, **Read differently** marks a difference in the images. A typeface change alone can trigger it. The address is [127.0.0.1:8269](http://127.0.0.1:8269/) while the command is running. Use `--no-browser` to open the page yourself or `--port 8270` if 8269 is occupied. Stop the service with **Ctrl+C**.

> The desktop reader opens my pages on this computer. The course stays in the directory I choose. The program sends no training pages to an external service. Each saved reading includes a copy of the source marks beside the proposed answer.

1. Where is the course stored?

2. What information is sent to an external service?

The first reply says that the reader opens pages on this computer. It misses the sentence specifying the directory. The second reply correctly quotes the statement about training pages. This only answers part of a question about information in general. You can check the [two screenshots](../evidence/stream-v1/notice-lessons/examples/) and [exact reply files](../evidence/stream-v1/notice-lessons/#does-the-answer-survive-a-trip-through-the-application).

## Save and reuse the marks

From the same shell, run a fresh reading and give its output to the reader as a new short page. Use unused output folders. The second reading checks the input format. It sees only the first answer.

```bash
example=evidence/stream-v1/notice-lessons/examples/note-1-text
tools/ilm-course ask "$model" --pin "$sha" \
  --page-file "$example/page.eqg" --question-file "$example/question.eqg" \
  --out .local/quotation-first
tools/ilm-course ask "$model" --pin "$sha" \
  --page-file .local/quotation-first/answer.eqg \
  --question 'Where is the course stored?' --out .local/quotation-again
```

Open `answer.png` beside `original.png`. Each has an EQG file. The first records the shapes the reader proposes. The second preserves the cuts from the input page, including marks without a known spelling. Inspect `reading.json` for the selected range, the course digest and each file’s SHA-256. `mass` describes competition between locations on this page. It is no guarantee that a quotation answers the question.

## Make a private course

Create a UTF-8 JSONL file with one example per line. The first line below accepts every occurrence of the literal answer. The second specifies a unique location among repeated words. A range starts at zero, includes the start and excludes the stop. It counts glyphs, including spaces.

```jsonl
{"page":"The returns desk closes at noon.","question":"When does the returns desk close?","answers":["at noon"]}
{"page":"Mon 09:00. Tue 09:00.","question":"What time does the desk open on Tuesday?","answers":[{"start":15,"stop":20}]}
```

Either input field can be text, a list of native symbol IDs or a relative file inside the lesson folder. A pictured example can look like this.

```jsonl
{"page":{"file":"notice.png"},"question":{"file":"request.eqg"},"answers":["until Friday"]}
```

Use PNG, JPEG, WebP, UTF-8 TXT or EQG files up to 32 MB each. Locations on a picture count the camera’s proposed marks. Literal labels match those proposals exactly. If no answer matches a lesson, the command names its line and stops. Use an explicit range for a drawing without a name.

Build a representative set of lessons and keep entire source documents apart for testing. The two short lines illustrate the format only. Keep your source and results in a private directory. The model may remember the words in a training example.

```bash
tools/ilm-course train .local/my-pages/lessons.jsonl --device cuda --out .local/my-reader
tools/ilm-course check .local/my-reader
tools/ilm-course open .local/my-reader
```

Training starts from the frozen base and defaults to three passes. The command uses GPU 0 for `--device cuda`. Omit that flag for CPU training. It writes a new directory containing `course.json`, `fit.json`, `loss.npy` and `update.safetensors`. Keep the printed digest to use with `--pin` on the next load. The ordinary application keeps its earlier readers.

## Choosing the update

The menu uses Small. It stores a 2.66 MB update and scored 57.86 word F1 with equal weight per held-out policy. Full stores 86.98 MB and scored 59.19. After merging either update the reader holds 24.04 million parameter entries. Full is available from the command line on the same workstation.

```bash
tools/ilm-course open .local/stream-v1/notice-lessons/full \
  --pin b6bbf0f96cfc93fbfa415fc39afa2ee7d6a0b53d11b6fc372bdcfbbf50d1333c
```

These results concern printed and typed English passages from historical privacy notices, each already selected to contain an answer. The separate short training run in the application check used 32 typed lessons and one picture. We verified that it trained, loaded and returned a quotation in a new process. Its accuracy is unknown.

[Measurements and limitations](../evidence/stream-v1/notice-lessons/) · [How the interval model works](../evidence/stream-v1/notice-lessons/law.md) · [Reader implementation](../equisymbol/quote_fit.py) · [Glyph format](glyphs-cli.md)
