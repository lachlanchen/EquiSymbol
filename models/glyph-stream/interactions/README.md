# Four visual readers for altered pages

These 381,666-parameter readers share a starting point and an identical sequence of training examples. Each learned from pairs of questions about a passage where two spans could be replaced by drawings. The [study](../../../evidence/stream-v1/jepa/interactions/README.md) compares auxiliary losses on the joint effect of questions and locations. All four checkpoints are terminal research comparisons. Inference needs only one checkpoint. No teacher or auxiliary projection is needed.

| File | SHA-256 |
|:--|:--|
| [interaction.safetensors](interaction.safetensors) | `138f2d459a99c4e196e5a2e4e7a6528f69e64cacef02b4e869aaf00a19af5143` |
| [whole.safetensors](whole.safetensors) | `af253901855a88518dc2ea2365ea8afcbf0492c29392c70eaa03097b4f1a820d` |
| [displaced.safetensors](displaced.safetensors) | `3883516060274b4db6e4814a001ffe198ddae436c2bc011fe33666831bc2220b` |
| [detached.safetensors](detached.safetensors) | `d516bb515db5aa7c68cf14523e96bd50018707b0cd7a615f1516ba9c40ec30e9` |

Run from the root of the source checkout. The C++ path restores an individual model without importing PyTorch. The example checks that the selected answer points to its original pixels. Substituting another model name keeps the input and answer format fixed.

```python
import json
from pathlib import Path
from equisymbol import ILM
from radial.ilm.shared import Reader, Page

name = "interaction"
home = Path("evidence/stream-v1/jepa/interactions")
pin = json.loads((home / (name + ".json")).read_text())["weights"]
path = Path("models/glyph-stream/interactions") / (name + ".safetensors")
model = ILM(reader=Reader.load(path, pin), edition=pin)
page = Page(model, "The ferry leaves before noon.")
reply = page.read("When does the ferry leave?")
assert reply.copy.apply(page.tape).visual == reply.visual
```

Inputs may include ordinary type, token projections, segmented photographs or unfamiliar drawings. A returned span is an extract from the page. The weights do not render novel drawings, supply transcriptions for unseen signs or generate free conversation. The altered-page results measure selection of the right drawing by location in context. They use repeated English and Chinese diagnostic material.
