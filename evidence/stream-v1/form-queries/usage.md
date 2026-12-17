# Read a form and keep its handwriting

[Input rules](population.md) · [Comparisons](protocol.md) · [Components](implementation.md) · [Python interface](../../../equisymbol/form_reader.py)

A field name can arrive as text, as a scan or as a strip of glyphs. The same encoder reads each request. If you type a name, the program first prints it in the chosen typeface. The page enters at its original size. The camera locates possible fields and values, and the reader estimates which field the request names. Each candidate field contributes a probability for every candidate value. The result is a rectangle in the original page. Its score measures agreement within the available proposals and can be high when the correct region is missing.

## Command line

Use the manifest and digest from your local training release. Store any returned images and coordinates privately. The model covers seven training languages using Latin letters, Chinese characters and Japanese scripts, with a separate English transfer test. The [document terms](population.md#access) apply.

```sh
python -m equisymbol.find_field invoice.png --field 'Total' \
  --manifest "$MANIFEST" --sha256 "$SHA256" --out first
python -m equisymbol.find_field invoice.png --field-image printed-label.png \
  --manifest "$MANIFEST" --sha256 "$SHA256" --out second
python -m equisymbol.find_field other-page.jpg --field-stream first/stream.png \
  --manifest "$MANIFEST" --sha256 "$SHA256" --out next
```

Use a new directory for each reply. The files include `value.png` (the original color rectangle), `stream.png` (one addressable glyph) and `location.json` (the half-open coordinates, confidence and contribution of each possible field). An unreturned region gives only a JSON record. Pass a previous value as a request when it names another field. A separate reader is necessary to spell or explain a value. An incorrect link can lead to real ink that answers a different question. Check the page before using a returned value.

## Repeated requests

```python
from pathlib import Path

from equisymbol.form_reader import Reader
from radial.stream_folio import Folio

reader = Reader.load(manifest, sha256)
opened = reader.open(Path("invoice.png").read_bytes())
for reply in opened.ask_many(["Total", Path("printed-label.png").read_bytes()]):
    if reply.position is None:
        continue
    recovered = Folio.read(reply.original.framed())
    assert recovered.cells[0].rgba == reply.original.cells[0].rgba
    print(reply.position, reply.mass)
```

Opening the form once reuses all 192 proposals and their appearance and geometry features. Questions remain independent. The [evaluation program](../../../research/form_queries/emit.py) archives the answers to the name, the alternative visual prompts and the empty control in one release. The [scorer](../../../research/form_queries/grade.py) first verifies every returned crop and frame against the original page. The paired decisions give equal weight to pages within each language, then to each of the seven training languages.
