# Read a page on one GPU

![A short report in the desk. The selected number 768 is highlighted in the paragraph. Both returned streams are shown.](reports/01-mixed/desktop.png)

The picture shows one paragraph of a research report. Type a question, paste its image or provide the glyphs directly. On this example Lines selected the three source marks for **768**. The amber highlight shows the evidence. Download the original glyphs and the model's proposed spelling separately. When a reply comes from the answer bank or the companion model the app has no equivalent source rectangle.

[Phone layout](reports/01-mixed/phone.png) · [Check design](protocol.md) · [All readings](check.json) · [Printer setup](launch.md) · [Camera comparison](../line-replay/) · [How the optional reader works](../ink-choice/)

## On the workstation

Run `ilm-view --serve` and open [the local desk](http://127.0.0.1:8269/) while the command runs. Use Ctrl+C to release the GPU. The interface accepts typing alone and makes no remote model calls. It uses the currently installed weights. It works on the training workstation with its local model files and pinned fonts. A clone of this repository alone does not include the complete installation.

For a file or a single question, run the commands from the repository root. Pick a new output directory for each reading.

```sh
ilm-view --page-file evidence/stream-v1/viewer/reports/01-mixed/input.png \
  --ask "How many trials were there?" --out trial-count

```

Open `trial-count/index.html` locally. Read `reading.json` for the decision and crop rectangles. Where available, `answer.png` and `answer.eqg` hold the proposed output, while `original.png` and `original.eqg` hold the source marks. A supplied stream may contain marks with no Unicode spelling. A chosen bank answer can be wrong even when perfectly legible.

For general photographs and mixed-language print use `ilm-view --auto --serve` or add `--auto` to the batch command below. It restores an additional local Qwen3-VL-2B-Instruct model. A learned page classifier selects a reader for each photograph. Direct text and framed glyphs stay with Lines. Without this flag the program uses the accelerated native reader alone. For CPU-only reading use `ilm-open --quick --cpu` or `ilm-ask --cpu`.

### Batches

One line supplies exactly one page and one question. Choose `page` or `page_file`, and `ask` or `ask_file`. Files may be text, images, native content ID arrays in JSON, explicit framed PNG, EQG or EQW. File paths in a manifest are relative to its directory. Paths on standard input are relative to the current working directory. Each example starts with an empty reading history. The process shares weights and operation schedules across questions.

```sh
printf '%s\n' \
  '{"page_file":"evidence/stream-v1/viewer/reports/01-mixed/input.png","ask":"How many trials were there?"}' \
  '{"page_file":"evidence/stream-v1/viewer/reports/02-pictures/input.png","ask_file":"evidence/stream-v1/viewer/reports/02-pictures/prompt.png"}' \
  | ilm-view --batch - --out report-readings
```

A failed input gets a record with its line number. The program proceeds to the next row and exits with code 2 if there was a malformed line or file error. A refusal by the reader is a measured output. An unexpected model failure stops the run. Inspect the stop, the engine name and the actual glyphs before acting on a reading.

## What it answered

These six paragraphs come from existing research reports. We wrote two questions about each before running the model. The replies below came from screenshots with typed questions. All 12 are shown. They illustrate the application and do not estimate general accuracy.

| Question and actual files | Expected | Returned |
| --- | --- | --- |
| [How many trials were there?](reports/01-mixed/) | 768 | 768 |
| [How many exact answers did the small reader return?](reports/02-mixed/) | 543 | 543 |
| [How many pages were there?](reports/03-mixed/) | 1,286 | 1,286 |
| [How many exact answers did the earlier scan specialist return?](reports/04-mixed/) | 2,006 | 2,077 |
| [How many trials included a short question?](reports/05-mixed/) | 384 | 384 |
| [In how many trials did the earlier pointer return the complete series?](reports/06-mixed/) | 245 | 245 |
| [How many research articles were used?](reports/07-mixed/) | 281 | 281 |
| [How many questions were there?](reports/08-mixed/) | 1,005 | 1,005 |
| [How many complete answers did the switch recover?](reports/09-mixed/) | 617 | 617 |
| [How many questions did the study include?](reports/10-mixed/) | 1,056 | 1,056 |
| [How many exact answers did Lines preserve?](reports/11-mixed/) | 543 | 543 |
| [How many GPUs did the reader use?](reports/12-mixed/) | single | Three |

The native reader gave ten exact answers in twelve trials under all seven input conditions. It selected the new score when asked for the earlier one and answered “Three” for a single GPU. Both mistakes persisted with clean text input. Reading more sharply cannot by itself fix these errors.

On 60 directly comparable text, ID, EQG, EQW and frame inputs, all five representations agreed on the visible answer, status and both output streams. The CLI reproduced all eight earlier benchmark returns we checked. A damaged row between valid requests produced a single error with the right address. The next eight requests retained their original numbers. A separate CPU invocation also recovered the earlier photographed example from relative paths.

Desktop and phone sessions reproduced the batch reply, evidence locations and glyph packets on all 24 mixed requests. Nineteen full records matched exactly. Five had internal differences. Startup took 4.90 s in this browser test. The cold batch subprocess took 12.34 s through 92 valid requests, one malformed input and the exported files, including 4.15 s to restore the reader. These elapsed times include application work outside the [resident measurement](../line-replay/). The listener was closed after testing.
