# Open visual alphabet

**[Download the 1.24 MB encoder](604223-detached.safetensors)** · [Trial results](../../../evidence/stream-v1/jepa/impressions/) · [Source](../../../radial/ilm/mark_encoder.py) · [Training objective](../../../radial/ilm/mark_learning.py)

The network accepts isolated impressions and encodes each in 128 dimensions. The output alphabet consists of any images you supply. A match names a location in that alphabet. Supply different printed forms in the same column of successive tapes to make them alternatives at that location. A blank alternative means unavailable.

The selected weights have 310,224 parameters and SHA-256 `bc32eef2e71524c536031f7995ceae356a953ffc61c7b32fa4135b9506117e4a`. They were trained from scratch on 14,831 Chinese character identities. The detached auxiliary head and all teacher weights are omitted. The other eight files with numeric prefixes are experimental controls. The [diffuse ink model](README.md) has a separate training objective and is incompatible with this encoder.

## Try the picture interface

Run from a source checkout with the visual dependencies and PyTorch installed.

```python
from PIL import Image
from equisymbol import ILM, Glyph
from equisymbol.alphabet import alphabet

model = ILM()
keys = model.stream("林河休水")
with Image.open("mark.png") as im:
    observed = model.stream(Glyph.from_image(im.convert("RGBA")))

alignment = alphabet(keys).align(observed)
alignment.original(0).visual.cells[0].original().save("original.png")
if alignment.hits[0] is not None:
    proposed = alignment.candidate(0)
    print(alignment.hits[0], proposed.projection.text)
    proposed.visual.cells[0].original().save("proposal.png")
```

Supply one dark mark on a light or transparent background. Use `model.stream(image)` for automatic page input, or `Glyph.from_image` for a supplied crop. Whitespace has no match. A near neighbour can be wrong, especially if the right entry is absent. Compare the original and proposal. The code never modifies the input. Supplying unlabelled examples removes text projection but preserves matching and output ink.

The [preparation procedure](../../../evidence/stream-v1/jepa/impressions/preparation.json) lists the fonts and coverage. This checkpoint is intended for comparing glyphs. It has no stage dictionary, historical chronology or language decoder. Performance on a font does not measure transcription quality on a photograph.
