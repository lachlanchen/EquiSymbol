# Predict a change in a visual reading

Both checkpoints contain an English and Chinese passage reader and a predictor for covered positions. The **reader** selects a span on a visible page. The **predictor** estimates how much the representation of a covered location would change, and in which direction, if the reader could see the question. The predicted quantity includes effects from shape matching. It has 64 components per location. It is neither a transcription nor a calibrated probability of an answer.

[Effect](effect.safetensors) lets prediction gradients change the reader during training. [Detached](detached.safetensors) trains its predictor on the same task but stops that gradient at the reader. These are the first prespecified pair, seed 604107. Both are research checkpoints. The [protocol](../../../evidence/stream-v1/jepa/protocol.md) evaluates three seeds per condition. The default visible-page reader is unchanged.

## Inspect a covered place

From the repository root with the [training libraries](../../../requirements-stream.txt) and [visual dependencies](../../../requirements-ink.txt) installed, run

```sh
python -m radial.ilm.predict --model effect --question 'When does the ferry leave?' \
  --source 'The ferry leaves at noon.' --at 20:24 --output masked
python -m radial.ilm.predict --model effect --question 'When does the ferry leave?' \
  --source 'The ferry leaves at noon.' --at 20:24 --reveal --output revealed
```

Addresses count **measured glyphs** from zero. The right edge is excluded. The four positions above cover `noon` with the training print. Different renderers can combine letters. Repeat `--at` for disjoint regions. With a book photograph use `--source-image page.jpg`. Node 22 runs the local page filter. Pass a framed reply back through `--source-frame`, its HTML version through `--source-stream`, or insert a drawing as one position with `--source-glyph`. Use `--source-tokens` with a JSON array of native content IDs and `--source-qwen` for partner IDs with the matching tokenizer. The same options exist for questions. No external language model is called by these commands.

```python
import numpy as np
from radial.ilm.forecast import PredictiveReader
from pathlib import Path

net = PredictiveReader.bundled()
page = net.stream("The ferry leaves at noon.")
question = net.stream("When does the ferry leave?")
hidden = range(20, 24)
before = net.inspect(question, page, hidden)
after = net.inspect(question, page, hidden, reveal=True)
assert before.prediction.values.shape == (4, 64)
assert before.prediction.values.equal(after.prediction.values)
print(after.comparison())  # one cosine with the revealed student state per position

answer = net.read(question, page)
assert answer.copy.apply(page).visual == answer.visual
Path("reply.html").write_bytes(answer.sheet())
Path("reply.png").write_bytes(answer.png())
print(answer.projection.text, answer.origin)

with np.load("masked/fields.npz") as saved:
    assert np.array_equal(before.prediction.values.numpy(), saved["predicted"])
```

The first two arrays in `fields.npz` are `predicted` and `erased` after the position index. Both passes hide exactly the same cells. Erasing the **question** additionally holds its length fixed and removes its visual identity. `difference` subtracts the second prediction from the first. `inspection.json` records the contributing windows, checksums, vector norms and original source identity. `--reveal` adds `revealed` and `cosine` from the complete page seen by the exported student. The moving target used during training is absent. The question effect on the intact student and the difference between two forecasts are different quantities.

For multi-window pages every covering window hides **all** requested sites it contains. The output is the mean vector at each site in the requested order. The visual page limit is 262,144 cells. Keep the question at or below 576 cells on a scrolling page. No summary from a distant window is used at a site outside that window. The location inventory comes from the supplied stream. For photographs, cutting the page happens before the mask. Supply already measured cells with placeholders if the original strokes must be withheld even from that step. The inspection receipt also includes a source fingerprint. Keep it private with private inputs.

## Reuse a reader

Each file has 381,666 reader parameters and 16,704 predictor parameters. An [independent student load](../../../radial/ilm/weights.py) ignores the extra tensors. The ordinary span reader can run without PyTorch. For just the reader use `Model.load(path, sha256)` from [the main interface](../../../evidence/stream-v1/ilm/). `PredictiveReader(path, sha256)` also accepts a new paired checkpoint from [the training command](../../../evidence/stream-v1/ilm/adapt/). For a custom objective, interpret its output under that objective. The change interpretation applies to the supplied models.

The reader must select a span even if the page contains no answer. Selection does not invent text for unknown glyphs. Two distinct original marks can have identical small measurements. The copied original remains available by address. [Model and training identifiers](models.json) bind both releases. The [export checks](../../../evidence/stream-v1/jepa/interface.json) use authored inputs to test that information boundary. They are separate from the answer evaluation.
