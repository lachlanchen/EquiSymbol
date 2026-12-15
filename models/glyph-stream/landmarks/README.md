# Conserved visual matches

The reader [allocates one unit per distinct run](../../../evidence/stream-v1/page-encoder/glance/landmarks/design.md) shared by the question and passage. Each run is a sequence of identical glyph images, regardless of transcription. A pair of learned projections adds 10,560 weights to the 381,666 in the underlying reader.

| File | Run weighting | Parameters | Training record |
|---|---|---:|---|
| [budget.safetensors](budget.safetensors) | One unit shared by all occurrences on a side | 392,226 | [Terminal state](../../../evidence/stream-v1/page-encoder/glance/landmarks/budget.json) |
| [copies.safetensors](copies.safetensors) | One unit per matching occurrence | 392,226 | [Terminal state](../../../evidence/stream-v1/page-encoder/glance/landmarks/copies.json) |

Use the public Python interface in the source checkout. The CPU kernel requires Linux x86-64 with AVX2, FMA, a C++17 compiler and libmvec.

```python
from equisymbol.budget import budget
from pathlib import Path

reader = budget()
page = reader.page("河水向东流。河边的小船向北行。")
answer = page.read("河水流向哪里？")
Path("reply.png").write_bytes(answer.png())
print(answer.projection.text)
```

Check the address before relying on the answer. Like the underlying reader, this model selects an interval even if no supported answer exists. It processes up to 960 cells per window and can return 1 to 96 consecutive cells. See the [complete comparison](../../../evidence/stream-v1/page-encoder/glance/landmarks/result.json).
