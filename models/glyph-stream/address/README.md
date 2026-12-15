# Two positions on a page

A typed question, native token sequence, picture or an earlier answer supplies the search key. The learned relation in these weights is a headword and its date label in John Ayto’s *Word Origins*. Each output can return a contiguous piece of the input or decline independently. A date reply is an image at an address. It does not establish an interpretation of the date.

[Browser reader](https://lachlan.lazying.art/EquiSymbol/address.html) · [Book experiment](../../../evidence/stream-v1/ilm/book/address/) · [Portable implementation](../../../evidence/stream-v1/ilm/book/address/portable/)

## Read a scan

Use the project root, [ink dependencies](../../../requirements-ink.txt) and Node 22. The visual filter loads two signed numeric arrays from [the bundled book reader](../../../docs/book.html).

```bash
python -m radial.ilm.locate \
  --weights models/glyph-stream/address/predict.safetensors \
  --sha256 0c29ff9480d28645dc0018c864e95b811a8664997f1950d2246d0ced994bff57 \
  --question attention --source-image page.png --output reading
```

Use a new output directory. The answer record is `reading/reply.json`. Each nonempty part produces a PNG frame, an image-only HTML sheet and a binary packet. Try `--question-frame reading/first.png` on the following page when the answer has at most 24 glyphs. A frame carries the ink and boundaries. A packet carries a zero-based address and extent within one particular field. Never replay a packet on a different page or segmentation.

## Reuse the visual stream

```python
from pathlib import Path
from radial.ilm.address import Reader
from radial.ilm.tokens import Pieces, vocabulary
from radial.ilm.spacing import SpacedInput

reader = Reader.load(
    "models/glyph-stream/address/predict.safetensors",
    "0c29ff9480d28645dc0018c864e95b811a8664997f1950d2246d0ced994bff57",
    layer=SpacedInput(press="trained"),
)
field = reader.page(Path("page.png").read_bytes())
token_key = Pieces.native(vocabulary().encode("attention"))
reply = field.ask(token_key)
for role in (reply.first, reply.second):
    assert role.verify(field.tape)
    if role.answer is not None:
        print(role.position, role.answer.visual.fingerprint)
```

`Reader.load` uses the original camera when no layer is specified. The optional [line-spacing check](../../../evidence/stream-v1/ilm/book/spacing/) tests whether regularly repeated paragraphs were mistaken for individual lines. Inspect the ordered, original-resolution pictures through `field.tape.cells`. Supply an existing tape or an anonymous `Folio` directly to retain its glyphs. Removing names leaves the visual scorer unchanged. The two outputs are chosen independently and can conflict. Always check the original before quoting a result.

## Models and costs

All three states share the same measurement and the same one-seed course. Fixed uses a nontrainable Walsh frame. Learned updates this frame from its initial value. Predict retains the fixed basis and learns from the masked visual prediction objective during training. The extra predictor and its targets are unnecessary for deployment. These states carry no answer bank or transcription model.

| State | Learned reader parameters | File bytes | SHA-256 |
|---|---:|---:|---|
| Predict | 130,530 | 526,064 | `0c29ff9480d28645dc0018c864e95b811a8664997f1950d2246d0ced994bff57` |
| Fixed | 130,530 | 526,064 | `7ef7277f3fe66749dc80214d0620c670c2fc753915640d59b719c18b77d32e3c` |
| Learned | 132,578 | 534,328 | `7d7ab5ac257c5d1f8d1147aa77f8886ee3566c7393090f8e69f47eea9710300b` |

A photograph also uses 34,276 filter parameters. The browser ships the predesignated Predict intervention. The two returned addresses require 80 bytes each. The decoded packet recovers the selected original pixels. The selection can still be wrong. The Walsh layer saves 2,048 trainable scalars relative to training an extra basis, with zero savings against a single minimal linear map. These measurements do not imply a hundredfold reduction at matched quality.
