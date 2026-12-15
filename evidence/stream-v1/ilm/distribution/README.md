# One visual stream, three kinds of output

[Try the reader and the predictor offline in a browser](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry) · [中文例子](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=zh&sample=river) · [Source](../../../../equisymbol/) · [Installation audit](isolation.json)

A passage can arrive as text, byte tokens, a photo, individual drawings or any mixture of the four. The visual heads receive ordered glyphs. An editable tape keeps the original RGBA cells and a separate record of where they came from. Replace a glyph and the old text at that position becomes unknown. A drawing never has to be in a character table.

| Call | Learned operation | Returned value |
| --- | --- | --- |
| `page.read(question)` | Select a contiguous passage of up to 96 glyphs | The original pixels, protected address, evidence and any exact transcription |
| `page.inspect(question, sites)` | Estimate how the question changes hidden visual states | A 64-coordinate prediction per site and an erased-question control |
| `page.write(question)` | Draw a glyph, lift a strip from either input or stop | The emitted images in order, physical origin of each cell, stop and optional text |

These are separate trained heads. The caller selects one. The span model always chooses an interval, including for questions the passage cannot answer. The [writer](../../../../models/glyph-stream/pen/) is experimental. It can copy an entire sentence, write a wrong answer or leave part of a visual answer unnamed. No chat service is involved.

## Install from source

[Version 0.7.0](readers/documents/alphabet/relations/desk/pipeline/) provides one programmable interface for photo, typed and token inputs, glyph edits, evidence inspection and visual output. The [intermediate release](readers/documents/alphabet/relations/desk/pipeline/../) added illustrated lookup by a learned subject pointer.

[Version 0.5.0](readers/documents/alphabet/relations/) adds the 64-coordinate reader and an optional page writer that accepts a visual prefix. Long pages are searched automatically. The answer can retain a compact record when several symbols print identically. The large writer requires a separate export.

[Version 0.4.0](readers/documents/alphabet/) accepts a new alphabet as a tape of pictures. The optional visual encoder learns from paired impressions without memorizing a class list. Compare two drawings, inspect the proposed and original addresses, or fit and export your own metric. [Measured transfer and failure cases](../../jepa/impressions/) include missing characters.

[Version 0.3.0](readers/documents/) keeps one page available for reading, regional ranking, editing, long quotations and masked feature prediction. Install the optional `regions` dependencies (SciPy 1.10 or later in the 1.x series) to fit a small scorer for your own labelled regions. Reading with the bundled scorer does not need SciPy.

[Version 0.2.0](readers/) adds a named choice of seven readers. It also moves unknown images between answer positions for training. The same page, pen and optional vocabulary bridge work across these readers.

Use Linux x86-64, AVX2, FMA, a C++17 compiler with glibc libmvec and Python 3.10 or later. The measured system used Python 3.10.13. Use Node 22 for automatic camera input. Pango, Cairo and fonts for the requested language are needed for the optional `press="shape"`. The default training press comes with the wheel. The first CPU read compiles its local kernel in a temporary directory.

```sh
git clone https://github.com/lachlanchen/EquiSymbol.git
cd EquiSymbol
python -m pip wheel --no-index --no-deps --no-build-isolation . -w build
python -m pip install 'build/equisymbol_ilm-0.7.0-py3-none-any.whl[learn]'
```

The base dependencies are listed in [requirements-ink.txt](../../../../requirements-ink.txt). With them already installed, add `--no-index --no-deps` to the install command for offline use. Install a compatible Torch 2.6 or later in the 2.x series for writing, training and prediction. CPU is sufficient. For the optional Qwen3-VL vocabulary install `tokenizers>=0.21,<1` and supply the original tokenizer file. There is no implicit download. The wheel builds from this checkout. No package registry publication is required.

## Read and intervene

```python
from equisymbol import ILM, Glyph, Pieces, TokenBridge
from pathlib import Path
from PIL import Image

model = ILM()
p = model.page("The ferry leaves at noon.")
q = "When does the ferry leave?"
r = p.read(q)
print(r.projection.text)            # noon
Path("answer.png").write_bytes(r.png())
assert model.stream(r.png()).visual == r.visual
assert r.copy.apply(p.tape.blind()).projection.text is None

# Change the first covered letter, including its alpha bytes.
g = Glyph.from_image(Image.new("RGBA", (9, 14), (3, 6, 9, 191)))
edited = p.replace(20, g)
assert edited.tape.projection.holes == (20,)
a = p.inspect(q, range(20, 24), reveal=True)
b = edited.inspect(q, range(20, 24))
assert a.prediction.values.equal(b.prediction.values)

# A token need not end at a code point boundary.
piece = Pieces.external([b"\xe5", b"\xad\x97"])
t = model.stream("ferry ", piece, g)
assert t.projection.cells[-2:] == ("字", None)
assert TokenBridge.native().project(t) is None
```

`reveal=True` performs a subsequent observation of the full page with the exported student. Its diagnostic cosine is different from an answer grade. A causal effect is not identified by this calculation. The [JEPA experiment](../../jepa/) found a small improvement on one test and failed the joint improvement criterion.

Pass a PIL image or its encoded PNG/JPEG bytes directly to `model.page`. The camera locates lines, then crops their original pixels. Use `model.input.scan(image)` to inspect both sets of boxes and `layout.paired()` for corresponding views. A framed output bypasses segmentation. A [second camera](../book/biography/texture/protocol.md) is available as `ILM(layer=DenseInput(press="trained"))`, importing `DenseInput` from `equisymbol`. Use a `Glyph` for an individual symbol with no automatic segmentation. Photos carry no implied transcription. Mixed inputs insert no automatic whitespace.

```sh
python -m equisymbol read --question 'When does the ferry leave?' \
  --source 'The ferry leaves at noon.' --output quote
python -m equisymbol.predict --question 'When does the ferry leave?' \
  --source 'The ferry leaves at noon.' --at 20:24 --reveal --output hidden
python -m equisymbol write --question 'What flows east?' \
  --source '河水 flows east. The boat goes north.' --pictures-only --output drawn
```

Use new output directories. The first and third commands preserve the physical answer in a framed PNG and in an HTML strip when it contains any marks. Inspect `answer.json` for lifting, drawing, termination, carrier and projection records. A later call accepts the PNG with `--source-frame` or the strip with `--source-stream`. `--source-image` segments an ordinary unmarked page. Repeat flags to concatenate inputs.

## Attach another model

* `TokenBridge(words, encode)` accepts a tuple of literal byte spellings in ID order with `None` for a reserved ID. Convert content IDs with `bridge.pieces(ids)`. Call `bridge.project(r)` on the emitted result. This requires a complete projection and lossless tokenization.
* `TokenBridge.qwen(path)` loads the [checked vocabulary](isolation.json) without any Qwen model. The CLI exposes `--qwen-tokenizer`, `--source-qwen` and `--qwen-output`. Added tokens and Unicode normalization are disabled. A special token cannot stand for an unencoded drawing.
* `ILM(reader=SpanHead(choose))` calls a custom function with a question folio, the tuple of source glyphs and the requested mode. Return the start index, exclusive stop and score. The framework checks the range, transports the address and recovers the original pixels. A stale address fails on an edited page. See [tests](../../../../tests/test_ilm_distribution.py).
* Supply a different `pen` implementing [Pen](../../../../radial/ilm/language.py), or use a different `PredictiveReader`. The bundled span head is Together. The masked head is Effect. `ILM.load(path, sha256)` binds both to the specified local checkpoint. A checkpoint lacking a predictor will reject inspection.

## Train on additional pages

Run `python -m equisymbol.train examples.jsonl --output next --press trained --batch 2` with the [sample course](../adapt/examples.jsonl) or a larger collection in the [same format](../adapt/). `--device cuda` selects one GPU. Keep a disjoint reading panel. Running with `--until 1` stops at a recoverable update. Resume using `--resume` and the digest of the saved status. The two-field trainer and reader use `python -m equisymbol.train_pairs` and `python -m equisymbol.read_pairs` with [their own course](../pairs/). Training a reader leaves the drawing model unchanged.

## What was checked

The [latest installation](readers/isolation.json) reproduces the following historical checks. See [the current release](readers/) for its two build hashes and the additional learning exercises.

Two builds of version 0.1.0 produced the same 17,897,827 bytes, SHA-256 `e2af2e1d83362f5fa70e3701a5ea7b2743fcdbc146c2b1ff4e446e55aa80eab0`. The test installation occupied 30,323,919 bytes excluding dependencies. Pip updates its installation index, which was checked separately from the original archive index. Python file-open attempts in the audit include misses for bytecode caches.

The [checker](../../../../research/check_ilm_distribution.py) installed the wheel in a temporary directory, with package indexes disabled and dependencies supplied by the host. The [isolated process](../../../../research/probe_ilm_installation.py) checked for checkout access and network calls. The original and installed camera each recovered 133 bands and 5,360 glyphs on the first training page of the Word Origins study. This is a parity check on one full printed page. It does not estimate segmentation accuracy. The short four-update course produced identical terminal weights with and without interruption. A separate tokenizer check supplied only the external vocabulary.

| Author example | Span reader | Free writer |
| --- | --- | --- |
| When does the ferry leave? | noon | 21 glyphs, two ambiguous |
| 河水流向哪里？ | 东流入大海 | 这条河向东流入大海。 |
| What flows east? | 河水 | north |

All three writers stopped naturally. The last answer attributes a boat's direction to the river. These illustrative inputs check the installation, including a failure. For quality on independent passages see the [reader](../../page-encoder/intervals/), [prediction](../../jepa/) and [writing](../../page-encoder/writing/whole-ink/) comparisons.
