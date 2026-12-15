# One document, one set of glyph positions

Load a visual document once and ask several questions about the same ink. Each mark retains its original rectangle and RGBA values. A mark may also have a name. The reader sees the image. The name can be recovered only after a visual selection. This is useful for a page that mixes ordinary print with drawings for which a tokenizer has no entry.

[Install 0.3.0 from source](../../#install-from-source) · [Try the single-page browser reader](https://lachlan.lazying.art/EquiSymbol/ilm.html?lang=en&sample=ferry) · [Python interface](../../../../../../equisymbol/documents.py) · [Release verification](isolation.json)

## Ask about a region or an arbitrary span

Use one model for several documents, and reuse a document across questions. The model's first visual features are computed once for each distinct page shape. Changing the question still recomputes the question-specific layers. A span answer contains at most 96 glyphs. A supplied region may be longer.

```python
from pathlib import Path
from equisymbol import Document, shared_reader

model = shared_reader()
a = "Bamboo grows on the hill."
b = "A ferry carries visitors across the river."
doc = Document(a, b, model=model)
q = "What carries visitors across the river?"
bounds = [(0, len(a)), (len(a), len(doc.tape))]

answer = doc.read(q)
lines = doc.regions(bounds)
rank = lines.rank(q)
sentence = rank.reply(doc.tape)
print(rank.order, sentence.projection.text)
Path("quoted.png").write_bytes(sentence.png())
assert sentence.copy.apply(doc.tape).visual == sentence.visual
```

The optional [region model](../../../evidence-sentence/lines/) placed the second sentence first in this example. The span reader can select a different portion of the page. Neither model decides whether the question is answerable. This illustration uses two supplied intervals. For an image, `Document(Path("page.png").read_bytes(), model=model)` runs the input layer automatically. Use the [capture options](../../#read-and-intervene) to choose a dense-text layer, keep a framed page, or pass the raw token bytes of another model. When camera segmentation is uncertain, inspect `doc.tape.doc.index`. Intervals use half-open **cell** coordinates, which need not equal Unicode offsets.

## Change a drawing

The following deliberately tiny mark contains a transparent pixel with nonzero RGB. It tests whether an unknown shape can survive the interface.

```python
from equisymbol import Glyph

mark = Glyph(2, 2, bytes([5, 70, 20, 255, 4, 4, 4, 0] * 2))
edited = doc.replace(0, mark)
only = edited.quote(0, 1)
assert only.visual.cells[0].rgba == mark.rgba
assert only.projection.text is None
```

Changing a cell returns another document and invalidates earlier cached features and addresses. The first document stays usable. A [protected quotation](../../../evidence-sentence/quotation/) recovers the original cells even when the resulting text is incomplete. A preview can differ after display scaling. Use `only.visual.cells` for an exact comparison.

## Use a joint-embedding predictive objective

A joint-embedding predictive architecture (JEPA) learns to predict features of part of an input from a view in which that part is unavailable. Here `inspect` hides specified glyphs. The predictor returns a vector at each requested site. Passing `reveal=True` adds a separate comparison with the original. The [measurement](../../../../jepa/) uses a second pass in which the question is erased to isolate what the question contributes.

`fields` reads the entire visible document. The resulting vectors can supply training targets. Keep them out of any masked input. The [interaction objective](../../../../jepa/interactions/grid/) compares how two marks respond differently to two questions. It removes additive effects shared across a row or column. It is an experimental objective. It has not demonstrated a general reading improvement.

With the optional `learn` dependencies, the next example checks the derivative on a free tensor. Substitute your predictor's output for `prediction` in training. The [training API](../#train-on-movements-of-unknown-shapes) includes an optimizer, a target encoder and export.

```python
from equisymbol import jepa
import torch

q2 = "What grows on the hill?"
masked = doc.inspect(q, [0])
other = edited.inspect(q, [0])
assert torch.equal(masked.prediction.values, other.prediction.values)
fields = doc.fields([q, q2])
target = fields.grid("effect").regions(bounds)
prediction = torch.randn_like(target, requires_grad=True)
loss = jepa.align(prediction, target.detach())
loss.backward()
print(target.shape, prediction.grad.norm().item())
```

## Fit a different region scorer

With the `regions` extra, provide one labelled option per document and question. Candidates can appear in any order. The final index identifies the desired option. The example fits the two questions above to exercise the API. Use different pages and independent questions for evaluation.

```python
from equisymbol import fit_regions, export_ranker, Ranker

head, training = fit_regions([(doc, q, bounds, 1), (doc, q2, bounds, 0)])
pin = export_ranker(head, "my-ranker.json")
restored = Ranker.load("my-ranker.json", pin)
reply = doc.regions(bounds, ranker=restored).read(q2)
print(reply.projection.text)
```

## What is included

The CPU document path uses the original 381,666-parameter encoder trained on visual questions. Hidden prediction uses 16,704 extra training-head weights. `doc.write(q)` loads a distinct [visual writer](../../../../../../models/glyph-stream/pen/). The release has no general conversational generator. A token bridge can import IDs from a language model without invoking it. Reading, quoting and measuring full fields work without Torch. Requesting masked predictions, gradients or the separate writer loads Torch.

Two offline builds produced the same 20,809,740-byte wheel with 211 entries. Its SHA-256 was `089cd96aa0048043c425b36982d1c49f0495f6764a8bb874161a1cd43b81224c`. The [isolated check](../../../../../../research/check_ilm_documents.py) compared the installed library with a source checkout, checked older release outputs and restored all seven earlier readers. It read a genuine page of 5,360 cells, imported native IDs, and carried an unnamed picture in a 141-cell quotation. The edited mark changed the visible representation and left the blinded prediction identical. The maximum complete-field difference from the Torch reference was 5.01 × 10⁻⁶ or less. The grid gradient differed from explicit enumeration by less than 7 × 10⁻¹⁸. These are integration and arithmetic checks. Accuracy and speed are reported for the [shared encoder](../../../../jepa/interactions/grid/reuse/) and [region scorer](../../../evidence-sentence/lines/) separately.

The initial verification requested a 6 GiB limit. The existing runner enforced a tighter 5 GiB limit and stopped before the build. The successful run used the 5 GiB limit, took 40.82 seconds on one CPU core and used no swap. The [previous distributions](../) remain reproducible at their recorded revisions.
