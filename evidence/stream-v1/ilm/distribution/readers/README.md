# A page shared by seven readers

[Install the framework](../) · [Verification plan](verification.md) · [Installed results](isolation.json) · [Source](../../../../../equisymbol/)

A passage can include an ordinary sentence, a photograph and a drawing that has never been assigned a character code. Assemble it once. The page keeps the original pixels. The reader sees a sequence of marks. What it returns can go directly into another visual model. Applying a vocabulary to that result is optional.

## Read the same page with different weights

```python
from pathlib import Path
from equisymbol import reader, TokenBridge

model = reader("budget")
page = model.page("The ferry leaves at noon.")
query = model.stream("When does the ferry leave?")
answer = page.read(query)
Path("answer.png").write_bytes(answer.png())

second = reader("exchange", layer=model.input)
other = second.page(page.tape)
assert other.tape is page.tape
print(other.read(query).projection.text)
assert model.stream(answer.sheet()).visual == answer.visual
ids = TokenBridge.native().project(answer)
```

For the trained press, split UTF-8 sequences are joined before drawing. To provide content IDs, call `model.stream(bridge.pieces(ids))` with the corresponding bridge. The optional `TokenBridge.qwen(path)` uses a local tokenizer, without running a Qwen language model. A missing transcription makes `project` return `None`. The saved image still contains its ink. The model can also [segment an ordinary page](../../book/) with its optical layer.

| Name | Visual reader | Masked inspection |
| --- | --- | --- |
| `original`, `more`, `together` | [Original, extended and paired training](../../../page-encoder/glance/parallel/) | Separate Effect model |
| `effect`, `detached` | [Two matched prediction objectives](../../../jepa/) | The reader's own predictor |
| `exchange` | [Training under exchanged drawings](../../../page-encoder/glance/swaps/) | Supply a predictor explicitly |
| `budget` | [Shared weight for repeated runs](../../../page-encoder/glance/landmarks/) | Supply a predictor explicitly |

`reader()` uses `together`. The caller chooses the model. No router sees the question. The four operations on a page are reading a span, replacing a mark, estimating hidden states and writing a new visual stream. Only the first depends on the chosen reader in every row. A custom `ILM` can also accept a new input layer, span selector and pen. The experimental writer remains independent of the reader. Changing the reader does not improve its generation.

## Train on movements of unknown shapes

Use the optional Torch dependency to create two paired views from a passage. Addresses are half-open ranges of glyphs in the original tape. When a name becomes a drawing the target moves with the edit. Both questions share both layouts.

```python
from hashlib import sha256
from pathlib import Path
from PIL import Image
from equisymbol import Glyph, ILM, challenge, restore
from equisymbol.learning import learner

marks = [Glyph.from_image(Image.new("RGB", (w, 19), "navy")) for w in (13, 14)]
lesson = challenge(ILM(), "Paris to Lyon at noon", ("From?", "To?"),
                   ((0, 5), (9, 13)), marks)
course = learner("exchange", device="cpu")
batch = course.prepare(lesson.pairs)
print(course.step(batch, kind="effect"))
data = course.export(prediction=True)
file = Path("student.safetensors")
file.write_bytes(data)
pin = sha256(data).hexdigest()
trained = restore(file, pin, prediction=True)
print([hit for _, hit in lesson.evaluate(trained)])
```

This example uses colored rectangles as an API check. It recovered two of four addresses after the one update. Both examples ran from the isolated wheel. Two further marks and `distractors=((6, 8), (17, 21))` make four sites compete on this page. See the [training comparison](../../../page-encoder/glance/swaps/contest/). The example exercises one update. For a full run use the [course format](../../adapt/) with held sources, measured checkpoints and a separate evaluation. `learner("scratch")` initializes a fresh selector. `adapt(file, pin)` starts a new optimizer and initializes a frozen target from the exported student. It does not resume an optimizer. Budget has two additional maps and requires its [own training code](../../../../../research/train_stream_landmarks.py).

## What passed

Two offline builds of version 0.2.0 yielded the same 20,784,327 bytes, SHA-256 `78559a790c103922ae1ef3c1e8ec3518a119f9f29fa64d644fd94e163251c290`. The [installation check](../../../../../research/check_ilm_readers.py) verified all 199 archive members and the installed records. Installed size was 33,447,171 bytes before external dependencies. The earlier photo, edits, visual prediction, writer, token boundaries, interrupted training and restored outputs all reproduced. The run used one CPU core and peaked at 960,237,568 bytes including the harness.

In a [second isolated check](../../../../../research/probe_ilm_readers.py), seven readers agreed with their respective source implementations. None imported Torch for quotation. They returned the original alpha bytes for an unnamed drawing on a one-mark page. That case tests transport. On the longer bilingual page, some readers returned the two characters 午间 and others included part of the arrival clause. The exercise did not establish reliable bilingual comprehension.

The exchange reader found both people in both layouts when two names became unfamiliar drawings. When two more drawings competed it missed all four. Two actual training steps used 36 and 30 covered groups and produced both a reader-only export (1,529,632 bytes) and a reader with predictor (1,596,936 bytes). Both forms reproduced the same selected answer, rejected altered bytes and restored the original student tensors. The [registered evaluations](../../../jepa/) address generalization.
