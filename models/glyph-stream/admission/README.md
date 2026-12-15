# Visual question regression

Both experimental readers use 400,866 learned parameters. Each model chooses a location on a page and returns the original glyph stream from that location. [Scores, timings and limitations](../../../evidence/stream-v1/page-encoder/glance/innovation/) cover the registered tests. Neither reader met both accuracy thresholds.

Use the repository checkout and its Python requirements. Keep the [training receipts](../../../evidence/stream-v1/page-encoder/glance/innovation/) in place. The loader verifies the selected weights against their receipt. Both versions work through the same ILM interface.

```python
from equisymbol import ILM
from radial.stream_question_admission import load
from radial.stream_scroll_reader import Scroll

pins = {
    "ridge": "0d1a426a0b2b28f0cfbe4b487f2cf25e2d9f71638c02fde3ae52b6316bc10cea",
    "scalar": "3128ac5c3105a2dc5d7081b94c2bd073f66b237e30dfc6ae5083908bdec9e80a",
}

def experimental(name="scalar", device="cpu"):
    sensor = load(name, pins[name], device=device,
                  weights=f"models/glyph-stream/admission/{name}.safetensors")
    return ILM(reader=Scroll(sensor), edition=pins[name])

model = experimental()
```

Pass a question and source to `model.read(question, source)`. For several questions about an image, start with `page = model.page(image_bytes)` and call `reply = page.read(question)`. `reply.visual` contains the marks. `reply.copy` addresses the original stream. `reply.projection.text` can be absent when no unique transcription is available. The weights include the visual span reader. Image preprocessing, typefaces and the optional writing model have separate costs.

[Ridge weights](ridge.safetensors) · [Scalar weights](scalar.safetensors) · [Reference implementation](../../../radial/stream_question_innovation.py) · [Reproduction check](../../../research/recount_stream_question_innovation.py)
