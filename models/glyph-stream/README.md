# From image or text to the same glyph stream

The input layer reads pixels, locates lines, estimates orientation and reading order, and produces Unicode and reversible byte-token spans. It takes an ordinary image without coordinates or transcription. It also accepts text directly. The three [trained optical modules](vision.json) occupy 15,326,656 bytes. Inference uses PyTorch on a CPU or GPU and does not call an external OCR or language service.

Run these examples from the root of [EquiSymbol](https://github.com/lachlanchen/EquiSymbol).

```sh
python -m pip install -r requirements-stream.txt
python -m radial.stream_input --image page.jpg
python -m radial.stream_input --text '文字與 glyphs' --write-symbols signals.json
python -m radial.stream_input --stream signals.json
```

```python
from pathlib import Path
from radial.stream_input import Input
from radial.stream_symbols import packet

layer = Input.load()
page = layer(Path("page.jpg").read_bytes())
typed = layer(page.text)
assert typed.ids == page.ids
print(page.text, page.rows)
print(page.spans)  # codepoint intervals, one per byte token

edited = layer({"codepoints": list(map(ord, "言語"))})
assert layer({"ids": list(edited.ids)}).text == "言語"
assert layer(packet(edited)).ids == edited.ids
```

A normal model call needs no intervention. For an experiment, pass a new text string, valid Unicode scalars or a canonical sequence of ordinary token IDs. The 16 control IDs cannot be injected as ordinary text. The beginning and end offsets of a token are half-open. Several tokens can cover the same rare glyph. Line coordinates refer to the upright working image. Position and confidence estimates come from visual recognition, with no substitution from a dictionary.

### Balanced symbols

The optional [interchange format](../../radial/stream_symbols.py) represents each of 16,384 IDs by 32,768 bits. A Walsh function and its complement give the same number of positive and negative signs for each ID. Distinct words differ in 16,384 bits. The strict decoding radius is 8,191 bit flips per word. Decoding rejects a point on the boundary. Larger damage may bring the signal inside a different word’s decoding ball. Use a separate authentication mechanism if origin matters.

Normally the model uses compact IDs and evaluates the same indexed projection. Expanding a word to 4,096 bytes is useful for perturbing and inspecting the representation. Packet export is limited to 1,024 symbols. No trainable parameters are required by this transformation. The [parameter savings](../../evidence/stream-v1/sharing/README.md) come from tying and rank allocation. The learned semantic vectors have no constraint of equal distance.

### What the measurements cover

The [development replay](../../evidence/stream-v1/adaptive-early.json) covers 728 individual images plus 180 page layouts. The early orientation exit preserved every text and flow decision of the full model. On the first set, median one-core latency fell from [176 ms](../../evidence/stream-v1/continued-orient.json) to 43 ms. A weak historical scan transcription measures agreement only. The page test measures recovery of original marked lines from a whole page. Neither task establishes the quality of an answer written after reading.

The [history experiment](../../evidence/stream-v1/heritage-plan.md) has a separate, noncommercial local training inventory. This package contains the modern page reader. It does not redistribute the restricted historical samples or their derived model.
