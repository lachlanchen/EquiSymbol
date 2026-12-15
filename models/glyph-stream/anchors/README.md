# Ordered matches around a visual answer

Two 381,936-parameter research checkpoints for extractive reading in English and Chinese. The [matched comparison](../../../evidence/stream-v1/page-encoder/glance/anchors/) found no reliable benefit over the earlier compact reader. The example below reproduces a boundary error. The expected answer is the single character 水. The selected image continues into the next sentence.

From a source checkout with the training dependencies installed, run

```python
from pathlib import Path
from equisymbol import ILM
from radial.form_ink import text_folio
from radial.stream_anchor_reader import load
from radial.stream_scroll_reader import Scroll

reader = load(
    "ordered",
    "4afb8901d3a9adfd95d744bc1f4c6b4052104cc023387fbaad6cbc8fa0b767c5",
    weights=Path("models/glyph-stream/anchors/ordered.safetensors"),
)
model = ILM(reader=Scroll(reader))
page = "小明在纸上写了水。小红在纸上写了山。"
reply = model.read(text_folio("小明在纸上写了哪个字？"), text_folio(page))
print("".join(page[u["position"]] for u in reply.origin))
Path("selected.png").write_bytes(reply.png())
```

The example uses the study's 32-pixel face. The reply has no text label. The position lookup prints the selected source characters after the prediction. In the same checkout supplying both strings directly through the default training press selected 山 instead. Both selections were incorrect. Changing how type is rendered changes the evidence available to this reader.

To use the control, replace the name, fit digest and filename together. The loader validates the tensors against the corresponding archived fit record. The match features run at inference.

| Checkpoint | Fit SHA-256 | Weights SHA-256 |
|---|---|---|
| [ordered](ordered.safetensors) | `4afb8901d3a9adfd95d744bc1f4c6b4052104cc023387fbaad6cbc8fa0b767c5` | `084beaeb9754c16befb6328fc1bf1cce492fada68aba46593f50717c8574fb5e` |
| [unrestricted](unrestricted.safetensors) | `d73819a2fc05943df8560cb16dfd46f4f6bfd5869abeba5f99442b02f81dffdb` | `6f14a494f9cf47672726effa0c7c022de9609dc9f4c0d13c7db622d0c4b4b78b` |
