# Read a request for historical Chinese forms

Type a question, send a glyph stream or open an image of the question. The reader locates one character, compares the mark under that point with printed forms, and looks for the chosen heading in a named edition. It reads the pictured row labels to choose a sequence. The output contains the original drawings from the book. A drawing can remain an image throughout the exchange, even if there is no Unicode name for that shape.

This is a model for selecting and ordering **attested examples**. An ordered list does not establish a unique evolutionary lineage. Examples of a stage may be missing. The reader can confuse similar print, infer the wrong direction or open an unrelated entry. It does not date an unidentified inscription.

## Try the CPU reader

Use a Linux checkout and Python 3.10. The measured system uses Pillow with RAQM and the Debian packages `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core`. The first run constructs a local index of type specimens, independently of the headings in the book. It checks the pixel digest against the measured typefaces. Keep this index under `.local` for reuse. A sparse checkout can omit the large language models and private material.

```bash
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git
cd EquiSymbol
git show HEAD:illustrated-files.txt | git sparse-checkout set --no-cone --stdin
git checkout
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.read_illustrated --serve
```

Open the printed address in a browser on the same computer. Enter a question in English or Chinese and select **Find forms**. Expand the inspection panel to compare the pictured question, the crop at the predicted position and the page the reader selected. Each drawing in this edition has a link to its [Wikimedia Commons source](../ancient/chronicle/sources.md). Use **Save glyphs** to keep the answer as an EQG stream. The book has 3,476 drawings under 1,628 headings. All book access occurs locally.

The same reader works from a shell. Each call uses a fresh output directory.

```bash
python -m equisymbol.read_illustrated --text 'Show me the historical forms of 水 from the earliest to the latest.' --out water
python -m equisymbol.read_illustrated --text '日字的写法发生过什么变化？请从晚到早排列。' --out sun
python -m equisymbol.read_illustrated --image water/question.png --out photo
python -m equisymbol.read_illustrated --glyphs water/question/glyphs.eqg --out marks
```

`--tokens FILE` accepts JSON with `vocabulary` set to `native` and integer `ids`. Supply an entire photographed request with `--image`. Keep just one subject in a compact picture up to 1,024 by 384 pixels for the optical reader. An externally supplied crop or a proposed answer is unnecessary.

Each folder contains `reply.json` and the actual request pixels. The available evidence can include the predicted patch (`fixation.png` and `fixation.eqg`), a proposed heading (`title.eqg`), the page that was read (`entry.png`) and the emitted glyphs (`answer.eqg` and `answer.png`). An entry may be absent even when the character is known. Inspect the status and which heading the model read. A named miss has a heading but no output drawings. The original rasters are in `originals`, in the model's answer order.

## With a general model

An optional reader uses [Qwen3-VL-8B](../reading-field/source.json) to read the order and to propose a subject if direct visual identification fails. On the general desk, **Ask** is the ordinary question route. **Find forms** requests a sequence from the illustrated book. After installing the [general reader](../sightline/) use

```bash
python -m equisymbol.read_illustrated --serve --policy deferred
```

With `--policy joint` the large reader always runs. With `--policy deferred` it can skip the direction decision after an accepted, unavailable heading. The full model stays in memory. `--policy local` runs separate small networks for focus, direction and captions and has no large-model fallback. The score of any one path cannot be assigned to another.

The [experiment](protocol.md) uses a different research edition with the same decision rules. The options `--edition fit` and `--edition expanded` require locally licensed material. Neither is needed to run the default edition. Type and image support vary by script, size and font.
