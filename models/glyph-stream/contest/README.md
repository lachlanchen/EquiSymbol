# Visual answer exchanges

Two small readers were trained on the same pairs of questions. When an answer becomes one unfamiliar drawing, the desired output is the original drawing. No character identification is required. Each checkpoint contains 381,666 learned parameters. Both tend to select short answers. They remain experimental and did not pass the [joint test](../../../evidence/stream-v1/page-encoder/glance/swaps/contest/).

| File | Additional distractors in training | SHA-256 |
|---|---:|---|
| [two.safetensors](two.safetensors) | 0 | `0280abebf25f400fa2eb615afe4c5938dc5949bb7a31d630dec71dcf0bdfdfa0` |
| [four.safetensors](four.safetensors) | 2 | `f145c821b79d5b741cb332a3a08ab9f2afe121fdcf5f9ef898479c52515a0f49` |

With the source checkout on the Python path and the weight file in the current directory, restore the visual reader directly. Supply `question` and `source` as glyph streams, photographs or typed text.

```python
from equisymbol import ILM
from radial.ilm.weights import load_reader

pin = "0280abebf25f400fa2eb615afe4c5938dc5949bb7a31d630dec71dcf0bdfdfa0"
model = ILM(reader=load_reader("two.safetensors", pin), edition=pin)
reply = model.read(question, source)
print(reply.origin)
```

These checkpoints have no inspection head. The published quality figures use the fixed GPU runs. This CPU example describes access to the weights.
