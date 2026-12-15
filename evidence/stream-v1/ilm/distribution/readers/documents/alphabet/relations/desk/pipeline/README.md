# One editable view of language

[Run the checks](#installation-and-checks) · [Python](#keep-and-edit-a-visual-state) · [Command line](#read-a-passage) · [Local browser](#inspect-a-run)

EquiSymbol ILM 0.7.0 keeps both the observed ink and the stream the model uses. Send a photograph, text, token pieces, an earlier strip or a mark with no name. Change one cell and continue from that state. A reader can select original ink, a predictor can estimate a hidden representation, and a writer can emit a new sequence. The caller chooses the operation. The models share an interface and have distinct weights.

[![A trained reader selects Paris and shows the first cited glyph beside its source](studio/passage.png)](studio/passage.png)

## Read a passage

Run the commands from a directory outside the source tree after installation. Use a fresh output folder each time. The question and passage below are an interface check.

```sh
python -m equisymbol.stream read \
  --question "What is the capital of France?" \
  --source "Paris is the capital of France. Rome is the capital of Italy." \
  --output reading

python -m equisymbol.stream read \
  --question-ink reading/question.html --source-ink reading/source.html \
  --edit-source 0=L --output changed

python -m equisymbol.stream predict \
  --question-ink reading/question.html --source-ink reading/source.html \
  --sites 0 --reveal --output covered
```

Open `reading/answer.html` and inspect `result.json`. Each numbered cell has an origin. Reusing a saved strip restores the pixels. Keep the scene or the original record to retain the photograph's coordinates. The first answer was **Paris**. Replacing the first cell produced **Laris**. The reader points into the supplied passage and can return an error exactly as it appears. It can also choose a span when the answer is absent.

Use `--source-image page.png` to let the line reader cut an ordinary horizontal page. A field can contain a mixture of parts. Repeat `--question`, `--question-image`, `--question-ink`, `--question-mark` and `--question-tokens` in reading order. A mark contributes one whole picture. Tokens are a JSON array of native IDs. Each flag also has a source counterpart. `prepare` exposes the two streams without requiring an answer. `--pictures-only` omits the output interpretation.

[![Original page, measured rectangles and the returned span](studio/print.png)](studio/print.png)

## Keep and edit a visual state

```python
from equisymbol.pipeline import Pipeline

model = Pipeline()
q = model.prepare("What is the capital of France?")
p = model.prepare("Paris is the capital of France. Rome is the capital of Italy.")
answer = model.read(q, p)
print(answer.spelling().text, answer.locate(0))

other = p.replace(0, model.prepare("L").working.cells[0])
changed = model.read(q, other)
print(changed.spelling().text, changed.visual == changed.evidence)

masked = model.inspect(q, p, [0], reveal=True)
print(masked.prediction.values.shape)
```

Use `prepare` on a PIL image or mix it with text and `Glyph` objects. Passing a prepared scene preserves the measured boxes. The working cell drives selection. The observed cell remains available in `evidence` even after an edit. For an unlabelled glyph, `spelling().holes` gives the positions that lack an exact label. A copied drawing can survive intact without any transcription. Two glyphs with the same visible ink may need external identity information to recover different spellings.

The [masked predictor](../../../../../../../../jepa/) learns to predict the effect of the question on covered sites. In this example the prediction contains 64 coordinates. Changing the hidden first cell left both the prediction and its erased-question control bit-for-bit unchanged. The full-view reference changed by 2.128 in Euclidean norm. `--reveal` requests that extra pass after prediction. This tests the visibility boundary. It does not establish that the predicted state is accurate.

[![Masked position and latent vectors displayed in the workbench](studio/mask.png)](studio/mask.png)

## Write or consult a collection

`write` returns an answer without consulting a collection. The optional [print-feedback writer](../../../../../../../../page-encoder/writing/feedback/external/) consumes its own emitted ink during generation. With its weights in `$WRITER`, try

```sh
python -m equisymbol.stream write --feedback "$WRITER" \
  --question "Translate into English.
这是一张图片。" --output translation
```

The observed output was “This is a picture.” The writer emitted 18 cells and stopped. The optional learned readback can interpret shapes for which exact labels are unavailable. This sentence checks a working installation. On a separate 512-request translation panel the feedback model reproduced four complete references.

`consult` first selects a subject by its glyphs. Only that exact picture sequence goes to the collection. A missing entry remains missing. With authorized local [collection data](../) and the external writer, use

```sh
python -m equisymbol.stream consult --dictionary "$COLLECTION" \
  --feedback "$WRITER" --correction small \
  --question "Please show 山 with its pinyin and tone. Print a bronze inscription example, followed by a seal script example, and quote the entry for the origin in English." \
  --output mountain
```

The [collection replay](result.json) checked both corrections on typed text, saved ink and token pieces. In a separate missing-entry test the same selection was withheld from the index. No answer was substituted. Historical drawings quoted by the writer are evidence from the book. The model selects them and may misinterpret the entry. Neither the collection nor the external writer is included in the wheel. For a custom title-to-page mapping see the [Desk API](../).

## Inspect a run

The [browser check](studio/browser.json) ran 13 paths, including a mark with no name, re-entry of saved ink, an absent book entry, a changed hidden site and a narrow viewport. It checked model outputs against the [Python runs](result.json) and rejected invalid input. The optional local workbench is a source-tree application. The wheel needs no web service or external language assistant.

[![The writer's actual answer and its optional reading](studio/translation.png)](studio/translation.png)

## Installation and checks

Build in a checkout with the build dependencies installed. For the full command set use Python 3.10 or later and a compatible PyTorch installation from 2.6 up to 3.0, exclusive. Choose a device-appropriate build. The `learn` extra declares the PyTorch requirement. The optional saved optical matrix is passed with `--index`. Without it the matching index can be constructed at load time.

```sh
python -m pip wheel --no-index --no-deps --no-build-isolation . -w build
python -m pip install 'build/equisymbol_ilm-0.7.0-py3-none-any.whl[learn]'
```

[Two independent builds](isolation.json) gave the same 28,396,882-byte archive, SHA-256 `abd39278a02094ebe2380e505ce76f22e209a0b4d9fc67a9cf1ae4370d350d15`. The installed files occupied 41,837,670 bytes excluding dependencies and optional assets. The installation retained 246 prior files unchanged and reproduced the existing tests. [The expanded check](distribution.md) compared twelve new scenarios, including separate camera paths and full and compact book correction, with the checkout. It ran on one CPU core in 137.7 s and used 2.09 GiB peak group memory with no swap. These figures measure the complete check.

[Source](../../../../../../../../../../equisymbol/pipeline.py) · [Input checks](validation.md) · [Desktop checks](studio/interface.md) · [Changing print styles](../../../../../../../../page-encoder/writing/library/photographs/lines/context/)
