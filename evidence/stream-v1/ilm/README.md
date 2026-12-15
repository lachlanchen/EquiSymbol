# A visual language interface with an editable page

A passage enters the reader as ordered pictures. A question uses the same representation. A reply can point to several of the original pictures, including marks that have no digital name. A separate writer can draw new marks. The [prediction experiment](../jepa/protocol.md) asks what the model can infer about a covered part of the page before it sees those marks.

[Read full photographs and pair their glyphs automatically](book/). [Train on new pages](adapt/) with or without answer labels, inspect a covered representation, or [measure a CPU reader](portable/).

[Train an ordered pair of answers](pairs/) from the same glyph stream. Link intervals by the [automatic row](binding/) or score them independently. Each field can be unlabelled in training or absent from the page.

## Try a page

The [interactive reader](https://lachlan.lazying.art/EquiSymbol/bilingual.html?lang=zh&sample=traditional&compare=1) works in a browser. For the Python interface run in the repository root on Linux x86-64 with AVX2, FMA, a C++17 compiler, Pango, Cairo and fonts for your writing. Use Node 22 for automatic photo segmentation. See the [CPU requirements](../../../requirements-ink.txt) and [measured startup costs](portable/). The base reader runs without Torch. Training, prediction experiments and the optional writer also use the [research libraries](../../../requirements-stream.txt).

```python
from radial.ilm.language import Model, Pieces
from pathlib import Path

net = Model()
page = net.stream("The ferry is called ", Pieces.native([10941, 441]), ".")
question = net.stream("What is the ferry called?")
answer = net.read(question, page)
Path("answer.html").write_bytes(answer.sheet())
Path("answer.png").write_bytes(answer.png())
print(answer.projection.text, answer.origin)
assert net.read(question.blind(), page.blind()).visual == answer.visual
assert net.stream(answer.sheet()).cells == answer.visual.cells
```

The reader always picks a contiguous span of up to 96 source cells. It can be wrong even when the source contains the answer. It cannot abstain. The Together network bundled with the browser edition has 381,666 learned parameters. It receives only the pictures and the geometry of the question and page. No hosted model is required. Long pages use overlapping windows with [aligned scores](../page-encoder/scroll/). Use shorter questions for better coverage.

```sh
python -m radial.ilm read --question 'Who put the first photograph in the album?' \
  --source 'Ana took three photographs by the lake. Back at school, Tom put the first photograph in the album and Lee pinned the other two on the wall.' \
  --press trained --output reading
python -m radial.ilm read --question 'Which name?' --source-stream reading/answer.html \
  --pictures-only --output rereading
```

Use `--source-image` for an ordinary printed page. The automatic layer estimates lines or columns, finds rectangles on a preview and takes the original pixels. It can join close characters and split broken strokes. Use `--source-glyph` to supply a single drawing. The same options apply to the question. Repeat flags to insert images between strings. No space is inserted. `--source-file` accepts UTF-8. Native content IDs and optional Qwen3-VL content IDs use JSON arrays. External UTF-8 pieces use base64 strings. The latter can end inside a letter. The Qwen path requires its original local tokenizer and calls no Qwen generator.

## Read or change the intermediate page

```python
from PIL import Image
from radial.stream_folio import Glyph

photo = net.stream(Image.open("page.png"))
mixed = net.stream("水", photo, "water")
updated = mixed.replace(0, Glyph.from_image(Image.open("drawing.png")))
assert 0 in updated.projection.holes
assert updated.cells[1:] == mixed.cells[1:]
reply = net.read("Which mark?", updated)
recovered = reply.copy.apply(updated.blind())
assert recovered.visual == reply.visual
```

A cell keeps its width, height and exact RGBA bytes. The optional text lens stores input offsets, including multi-scalar forms, outside the neural reader. A replacement invalidates the label at that address. If any label is missing, the full projection is absent. The images remain available. The HTML output contains lossless pictures without executable code. The framed PNG preserves cell boundaries and transparent pixels.

The [protected coordinate](../../../radial/stream_scroll.py) uses three balanced 128-bit words for the start and one 256-bit word for length. The four guaranteed correction radii are 31, 31, 31 and 63 bit flips. The 80-byte code carries the address. The original page supplies the pixels. Separate digests check the source page and the returned strip. This coding adds no learned parameters. It increases wire length and does not authenticate a sender. Parameter savings come from the visual architecture.

## A controlled replay

In the [first implementation](https://github.com/lachlanchen/EquiSymbol/tree/d2ce162/radial/ilm), four authored layouts used the same question about a photograph album. Here are **all** the original model answers, with the two names interchanged in each language. The first writer [returned pictures](../page-encoder/writing/whole-ink/interface/) before any spelling was attached.

| Expected person | Extracted | Written |
| --- | --- | --- |
| 小周 | 林老师 | 林老师在湖边拍了三张照片。 |
| 小李 | 林老师 | 林老师在湖边拍了三张照片。 |
| Tom | Tom | Ana took |
| Lee | Tom | Lee |

Each model got one of four right. All 37 written cells were lifts. This checks the copy path. The [larger writing comparison](../page-encoder/writing/whole-ink/) measures free generation. The writer uses a separate local checkpoint and atlas. On that host use `net.write(question, page)` or replace `read` with `write` in the command above. The reply records which steps copied and which drew new pictures. An output with missing text remains a valid visual answer. A length cap counts as a cap.

The [protocol](protocol.md) and [receipt](check.json) cover all 32 input conversions (four input forms, two fields, four layouts), eight fresh CLI processes, and the original answer files. The receiver corrected maximal within-radius damage to all four words on each of the four layouts and rejected addresses applied to edited pages. The entire check used one CPU core with a peak of 1,211,473,920 bytes and zero swap.

For a separate predictive check we covered the first eight source cells on each page. We used the first [Effect fit](../jepa/fits/effect-604107.json), chosen by run order, and compared the result with erasing the visible question. Predictions changed at 32 of 32 addresses. Replacing only the covered ink made exactly zero difference at all 32. This establishes the information boundary in these examples. It cannot establish that the model understands the question.

The research interface exposes `Context.predict(question, page, sites)` for the covered vectors and `Context.encode(question, page, kind="effect")` for the measured change between showing and erasing the question. Each provides one 64-dimensional row per requested source address. The [API](../../../radial/ilm/context.py) can export a portable student alone or a student plus prediction head. Inference with the student alone does not require that head or the moving target encoder.
