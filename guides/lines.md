# Keep line breaks in a picture of a request

A heading, a question and an indented passage can contain exactly the same letters as a single sentence. A writer that only receives the concatenated cells cannot tell those layouts apart. Use `LineInput` when a physical line is an intentional unit, as in a short inscription or an instruction printed above the text to translate.

```python
from pathlib import Path
from equisymbol.layout import LineInput, paragraph, measure_breaks
from equisymbol.model import Model

# Supply weights and their published SHA-256 as in the local model guide.
reader = LineInput()
model = Model.load(weights, sha256, layer=reader)
photo = Path("request.png").read_bytes()
answer = model(photo, pictures_only=True, maximum=192)
print(answer.reply.stop)
```

The layer locates horizontal lines and proposes glyphs within them. It places the same anonymous return mark used in typed training before the first glyph of each new detected line. It supplies neither a transcript nor a page-specific label. A line split across several processing chunks receives only one break. Empty vertical space conveys no extra events.

## Look at the cuts before trusting them

The following comparison uses the same measured rectangles for each view. You can pass the resulting scenes directly to the writer. The layer also accepts typed pieces, native tokens and framed images in a single request.

```python
observed = reader.observe(photo)
report = measure_breaks(observed)
print(report.before, report.layouts_for_observation)
flat = paragraph(observed, view="flat")
with_rows = paragraph(observed)
raw = paragraph(observed, view="cuts")
for segment in with_rows.original.doc.index:
    if segment["kind"] == "layout":
        print(segment["start"], segment["between"])
```

* `flat` retains the ordinary joined optical reading. A word that wraps between lines may need this view.
* `lines` preserves the same substitutions and inserts return marks. It is the default of this optional input class. Existing models keep their original input policy.
* `cuts` inserts the same marks and passes the measured glyph crops to the writer. This lets the model see a character that the optical register would replace.

A copied image retains its source rectangle. A return inserted by the layer has a layout address between two rows and no rectangle. `before` uses zero-based positions **before** insertion. Keep the scene if positions matter. A standalone diagram can itself contain a return-shaped mark. For a fixed sequence of payload cells, `layouts_for_observation` counts the different break patterns that produce exactly the observed visual stream. Even a unique pattern can be a bad reading if the camera missed a line.

See the [local model guide](model.md) for supported files and the [paired printing study](../evidence/stream-v1/page-encoder/writing/glyph-law/student/layout/protocol.md) for the clean-print comparison. Vertical columns, curved baselines, photographs in perspective and soft wrapping remain separate problems.
