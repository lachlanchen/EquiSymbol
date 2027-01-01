# Pass marks to the next question

Use the installed `ilm-glyphs` launcher on the training workstation. The `ask` command runs the same reader as the [browser](glyphs.md) in a foreground CPU process. It does not start a server. It creates a new directory for each reading and refuses to overwrite one. The examples below start from the repository root.

## Turn a picture into a reusable glyph stream

Run the same native camera as **Read only**. On this workstation, use a new output directory for each call. No answer model is required to make the cuts.

```bash
cd /path/to/EquiSymbol
demo=evidence/stream-v1/reading-room/reader/desktop
tools/equisymbol glyphs "$demo/en-picture-page.png" --out my-page
tools/equisymbol glyphs my-page/both.eqr --out reopened
cmp my-page/observed.eqg reopened/observed.eqg
cmp my-page/proposed.eqg reopened/proposed.eqg
tools/equisymbol glyphs --text '月亮绕地球运行。' --out typed
tools/equisymbol glyphs "$demo/drawings-page.eqg" --out forms
```

A picture gives you `observed.png` with the original cuts in `reading.json`, the ordered crops in `observed.eqg`, the model's proposed strip in `proposed.eqg` and the pair in `both.eqr` if the two layers fit in 16 MiB. The same command accepts a trusted PDF with `--page 1`. It reads a rendering of that page. The EQR restores the crops but lays them out again, so keep the original image to preserve its geometry. Digital words, IDs and individual EQG streams have just one layer. A compatible strip also gives you a reusable `paragraph.png`.

```python
from pathlib import Path
from equisymbol.day.read_cells import Eye

eye = Eye()
src = Path("evidence/stream-v1/reading-room/reader/desktop/zh-picture-page.png")
page = eye.read(src)
print(len(page.observed), page.record["changed"])
print(page.proposed.text)  # None if any mark has no known code
assert eye.read(page.paired).observed.ink == page.observed.ink
page.save("my-chinese-reading")
```

Both the app and the command preserve unfamiliar drawings if they arrive as individual cells. A new photograph can introduce boundary, ordering and reading errors. Check the original image before relying on any name or number.

## Two questions from a published passage

```bash
sample=evidence/stream-v1/marked-evidence/example
ilm-glyphs ask --page-file "$sample/page.eqg" \
  --question-file "$sample/001/question.eqg" --out first
ilm-glyphs ask --page-file first/page.eqg \
  --question "How many company keys were there?" \
  --previous first/question.eqg --out second
```

Open `first/answer.png` to see the marks. The reader gets a previous *question* through `--previous`. The command above passes no previous answer. To read the answer itself, give `first/answer.eqg` as a page or a question.

An ordinary PNG can contain a line break or a clipped letter. Reading it again may change a decision. An EQG packet carries the cells themselves, including any shapes without names. Use it when a previous reading should survive exactly.

## A sequence of questions

When the page stays the same, open it once. Both **English · Passage** and **English · Conversation** can keep it open. The terminal command takes questions in argument order. The first question below is a glyph stream. The second is typed.

```bash
sample=evidence/stream-v1/marked-evidence/example
ilm-glyphs read --reader english --page-file "$sample/page.eqg" \
  --question-file "$sample/001/question.eqg" \
  --question "How many company keys were there?" --out reading
```

Open `reading/002/answer.png` and compare it with the marks in `reading/002/page.png`. A declined request has no answer file. `index.json` lists the completed readings and their records. It appears after the last question. To give each question a fresh context while keeping the same photograph open, add `--independent`.

In Python, load the reader once and give each conversation its own page. This keeps the camera's page features in memory. Call `reset()` to forget earlier questions. Closing one page does not close other conversations.

```python
from pathlib import Path
from equisymbol.glyphs import Reader

example = Path("evidence/stream-v1/marked-evidence/example")
reader = Reader("english")
with reader.open(example / "page.eqg") as book:
    first = book.ask(example / "001/question.eqg")
    second = book.ask(example / "002/question.eqg")
    second.save("later")
    book.reset()
    independent = book.ask(example / "002/question.eqg")
```

### Resume on the same page

`english` saves `memory.eqm`, a bookmark containing the most recent combined question and one row of visual attention. Its `focus.png` has one pixel per page mark, in order. A darker pixel carries more of the model's attention. It can point to the wrong place. The file `context.eqg` contains the question stream used to compute that distribution.

```bash
ilm-glyphs ask --reader english --page-file "$sample/page.eqg" \
  --previous reading/001/memory.eqm \
  --question "How many company keys were there?" --out resumed
```

Keep the original input. Use the identical string, file or ID sequence and the same release. A screenshot of the saved page or a different edition of that page can change the marks. In particular, opening an exported packet in place of the original photograph makes it a different input. The bookmark checksum helps detect mistakes. Keep the file private and use only bookmarks you trust.

For the ordinary passage reader (`cited`), pass its saved question as `--previous first/question.eqg`. The conversation reader can also replay that file. On a third question replaying just one earlier question can lose the location the model was tracking. To preserve this location use the bookmark.

[How the visual state is checked](../evidence/stream-v1/visual-memory/) · [Open-page measurements](../evidence/stream-v1/visual-desk/sequence.json)

## Carry the original marks to a new page

### Two illustrated pages from the terminal

Run these commands in the [project directory](../) on the training workstation. The first command reads a picture of a question and a picture of a passage. The second page gives radii for two different bodies. The reader gets the first reply between two stretches of new text. Keep the adjacent spaces.

```bash
base=evidence/stream-v1/question-desk/desk/inputs/en-print-solar
ilm-link ask --page-file "$base-first.png" \
  --question-file "$base-ask.png" --then-file "$base-second.png" \
  --before "What is the mean radius of " --after " in kilometers?" \
  --out eclipse
```

Read `eclipse/first/answer.png` beside `eclipse/second/question.png`. Inspect the first saved answer in a new process with the same second page.

```bash
ilm-link ask --page-file "$base-second.png" \
  --reuse eclipse/first/answer.eqg \
  --before "What is the mean radius of " --after " in kilometers?" \
  --out from-strip
cmp eclipse/second/question.eqg from-strip/question.eqg
```

Each reading writes a private folder with `record.json`, the page, the question and any answer. Keep the EQG files for re-entry. The `insert` record links the original reply to a half-open range in the new question. Start counting at zero. The reader can decline, leaving no answer file. If it declines on the first page, it skips the second. Choose a fresh output path each time.

Use `--page`, `--question` and `--then` for literal text. Each corresponding file argument also accepts a UTF-8 text file, a native ID array in JSON, an EQG file or a supported image. For a page of a trusted PDF, give the file and its one-based `--page-number` or `--then-number`. The text-only invocation below uses the same local reader. It can make different choices on pictures and typed passages.

```bash
ilm-link ask --page "日食发生时，月球运行到太阳和地球之间。月球的影子落在地球上，地面上部分地区的阳光被遮挡。" \
  --question "日食发生时，哪个天体运行到太阳和地球之间？" \
  --then "地球的平均半径是6371千米。月球的平均半径是1737千米。这两个数值都四舍五入到最接近的整数。" \
  --before 请问 --after "的平均半径是多少千米？" --out solar-cn
```

[See the saved results](https://lachlan.lazying.art/EquiSymbol/reading/link.html?lang=zh) · [Compare terminal files to the browser](../evidence/stream-v1/question-desk/desk/command.json)

[Run this reader outside the source tree](../evidence/stream-v1/question-desk/independent.md). The measured folder includes the complete bilingual model, its cameras, table and alphabet. Its Python dependencies are separate.

### In a Python session

See [the two pages](../evidence/stream-v1/question-desk/) in the browser. The example below uses the numerical reader on the training workstation. It opens three pictures. The first answer enters a second question without a string conversion. Spaces in the two text fragments count.

```python
from pathlib import Path
from equisymbol.day import reader
from equisymbol.linked_question import marks, read_pair
from equisymbol.responsive_page import Reader

where = Path("evidence/stream-v1/question-desk/desk/inputs")
def picture(which):
    return (where / f"en-print-solar-{which}.png").read_bytes()

eye = Reader.load(reader.INDEX, pin=reader.PIN)
a, bridge, b = read_pair(
    eye, picture("first"), picture("ask"), picture("second"),
    "What is the mean radius of ", " in kilometers?",
)
if bridge is not None:
    strip = marks(bridge.packet)
    assert strip.cells[bridge.start:bridge.stop] == a[0].answer.ink.strip_labels().cells
    with open("question.eqg", "xb") as file:
        file.write(bridge.packet)
    if b[0].answer is not None:
        with open("answer.eqg", "xb") as file:
            file.write(b[0].answer.packet().payload)
```

Open either file with **Add file**. Run in a directory without existing output files. The example leaves a file untouched if its name is taken. A refusal on the first page returns no assembled question or second reading. A refusal on the second page still allows you to inspect the question. The [comparison script](../research/question_desk/replay.py) checks the exact files delivered by the browser.

## Combine two answers without transcription

An answer file can be a fragment of a new question or page. The following example uses the third and fourth answers the **English · Screenshots** reader gave to [four pictured questions](../evidence/stream-v1/visual-desk/camera/) about a receipt experiment. The labels and punctuation come from the caller. The numbers come from the two files.

```python
from pathlib import Path
from equisymbol.compose import compose
from equisymbol.glyphs import Reader

samples = Path("evidence/stream-v1/visual-desk/camera")
a = samples / "ask2/answer.eqg"
b = samples / "ask3/answer.eqg"
sheet = compose(
    "The adapted reader got ", a, " totals right. The five-field reader got ",
    b, " totals right."
)
assert sheet.part(1).eqg == a.read_bytes()
assert sheet.part(3).eqg == b.read_bytes()
question = "How many more totals did the adapted reader get right than the five-field reader?"
r = Reader("math").ask(sheet.page, question)
r.save("difference")
```

[Open the result from the browser](https://lachlan.lazying.art/EquiSymbol/reading/calculation.html). Compare its two operand locations with `sheet.boundaries`. Entries run from zero up to the stop position, excluding that stop. The joins change neither the supplied cells nor their order. They add no spaces. A `Path` must point to EQG data. A string is literal text. You can also pass EQG bytes, an existing strip such as `r.answer` or an unlabelled folio. Check that a previous call returned an answer before using its marks.

Try the page and question pictures themselves.

```bash
sample=evidence/stream-v1/visual-desk/camera
ilm-glyphs ask --reader printed --page-file "$sample/page.png" \
  --question-file "$sample/ask0/question.png" --out picture
```

The two input files are the complete source pictures. The answer EQG file keeps the boundaries of the marks that the reader returned. Its pixels remain usable even if the model has no spelling for a mark.


## Give one bilingual model two pictures

From a checkout with the installed models, pass both the page and the question as images. Choose a new directory for each result.

```bash
demo=evidence/stream-v1/retained-answers/example
ilm-glyphs ask --reader unified --page-file "$demo/en/page.png" \
  --question-file "$demo/en/q1.png" --out read-en
ilm-glyphs ask --reader unified --page-file "$demo/zh/page.png" \
  --question-file "$demo/zh/q1.png" --out read-zh
```

The page and question can also be text or EQG, independently. Use the same reader from Python to make a new question depend on two emitted glyph streams.

```python
from pathlib import Path
from equisymbol.glyphs import Reader
from equisymbol.compose import compose

sample = Path("evidence/stream-v1/retained-answers/example/en")
reader = Reader("unified")
page = sample / "page.png"
a = reader.ask(page, sample / "q3.png")
b = reader.ask(page, sample / "q4.png")
if a.answer is not None and b.answer is not None:
    sheet = compose(
        "The adapted reader got ", a.answer,
        " totals right. The five-field reader got ", b.answer,
        " totals right.",
    )
    print(reader.ask(sheet.page, sample / "q6.png").record["action"])
```

Here the program supplies the connecting words. The model supplies the two quantities as marks. Inspect the [input files and outputs](../evidence/stream-v1/retained-answers/). Decisions on a compact passage can differ from decisions on the original page.

## Preserve two views of a screenshot

Reopen the same page twice with two different questions. Each file contains the ordered crops and the proposed reading of just that field.

```bash
pair=evidence/stream-v1/paired-stream/example
ilm-glyphs ask --reader printed --page-file "$pair/page.eqr" \
  --question-file "$pair/first.eqr" --out first-reopened
ilm-glyphs ask --reader printed --page-file "$pair/page.eqr" \
  --question-file "$pair/second.eqr" --out second-reopened
```

For a follow-up supply the preceding reading's `question.eqg` with `--previous`. Use EQR for the passage or current question. To capture a page and check both layers in Python, run the following from the project environment.

```python
from pathlib import Path
from equisymbol.glyphs import Reader
from equisymbol.paired_stream import PairedStrip

sample = Path("evidence/stream-v1/visual-desk/camera")
reader = Reader("printed")
first = reader.ask(sample / "page.png", sample / "ask0/question.png")
page = PairedStrip.from_answer(first, "page")
question = PairedStrip.from_answer(first, "question")
copy = reader.ask(page.eqr, question.eqr)
assert copy.emission.eqg == first.emission.eqg
assert copy.record["locations"] == first.record["locations"]
assert PairedStrip.loads(page.eqr) == page
another = reader.ask(page.eqr, sample / "ask1/question.png")
print(len(page), first.emission.text, another.emission.text)
```

`page.original` and `page.reading` are parallel folios. A `page.select(i, j)` slice keeps both layers and excludes position `j`. The proposal can contain an error. Supplying a trusted raw EQG deliberately asks the reader to use those shapes directly, skipping any earlier proposal. The two inputs can lead to [different answers](../evidence/stream-v1/paired-stream/). Both commands run the same local Screenshots reader.

## A page from a report

```bash
ilm-glyphs ask --reader printed --page-file report.pdf --page-number 2 \
  --question "What was the estimated minimum central pressure?" --out report
```

Here `report.pdf` is a trusted local copy of the [first report of the 2025 Atlantic season](https://www.nhc.noaa.gov/data/tcr/AL012025_Andrea.pdf). Page numbers start at one. The PDF reader paints the entire selected page at 144 dpi without annotations, then sends the pixels to the camera. The command never passes PDF text to the model. This example illustrates how to ask, and the [whole-page results](../evidence/stream-v1/visual-desk/) show when the reader missed an answer.

For a screenshot, replace the two PDF options with `--page-file page.png`. For a printed question use `--question-file question.png`. Both inputs accept UTF-8 text files, ordinary images, EQG packets and JSON arrays of this reader's integer IDs. For plain text, use `--page` and `--question` without files. Run `ilm-glyphs ask --help` for installed choices.

## Python

Run Python from this checkout in the workstation environment. Reuse the same instance across questions to keep its trained weights in memory.

```python
from pathlib import Path
from equisymbol.glyphs import Reader

example = Path("evidence/stream-v1/marked-evidence/example")
reader = Reader()
reading = reader.ask(example / "page.eqg", example / "001/question.eqg")
another = reader.ask(
    reading.page,
    example / "002/question.eqg",
    previous=reading.strips["question"],
)
if another.answer is not None:
    ink = another.answer
    Path("reply.png").write_bytes(ink.png)
    Path("reply.eqg").write_bytes(ink.eqg)
    initial = ink.select(0, 1)
    Path("first-mark.png").write_bytes(initial.png)
    print(ink.text, ink.ids, another.record["locations"])
```

A `str` is text, even if it looks like a filename. A `Path` opens a file. A list or tuple gives native token IDs. A `Strip`, its `.ink` or its EQG bytes provides the same physical sequence. For PDF input, use `Reader("printed").ask(PDFPage(Path("report.pdf"), 2), question)` after importing `PDFPage` from `equisymbol.glyphs`.

## What the files mean

| File | Contents |
| --- | --- |
| `page.png`, `page.eqg` | The page and the corresponding marks in reading order. The original raster can contain details ignored by the camera. |
| `view.eqg`, if present | The model's proposed reading of those marks. Compare the same positions on the page. |
| `question.eqg` | The reading of this question alone, available to the next turn. |
| `capture.png`, if present | The printed question before the camera proposed a spelling. |
| `answer.eqg`, `answer.png` | The accepted answer. A model can also return a short learned reply without a text location. |
| `original.eqg`, if present | The actual marks at the selected address when the proposed reply looks different. |
| `record.json` | Reader release, action, timing, source positions, rectangles, available names and file hashes. For a PDF it includes the file and image hashes. |

A reader that declines gives `reading.answer is None` and writes no answer files. If the research reader emits its learned refusal, `reading.emission` and `decline.eqg` preserve that strip. A separate empty decision has no emitted glyphs. A genuine answer can itself have `text is None`. In that case the EQG and PNG still work. No spelling or token list is supplied for that stream.

Array positions start at zero. The stop index is exclusive. Rectangle coordinates are left, top, right, bottom in the corresponding PNG. An address of kind `quote` identifies the source of the quotation. A `support` address records a predicted region. It can be wrong even when the answer text is right.

All the files belong to the local reading. Keep them private if the input is private. Verify the original page before relying on a number or a name.
