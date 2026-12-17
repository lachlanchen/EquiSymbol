# Keep a page open as a stream of pictures

[Interface](../../../equisymbol/reading_session.py) · [Original printed line](../one-model/examples/print.png) · [Unlabelled mark](../one-model/examples/mark.png) · [Measurements](replay.json) · [Local release](../one-model/)

A page retains each observed crop, its measured coordinates and the model's working interpretation. A replacement changes only that position in the working stream. Questions and drawing use the updated stream. Evidence always comes from the unedited source. A photograph that the line camera has opened with optical probabilities retains that distribution for each unedited site. The reader recomputes visual agreement with every new question.

```python
from pathlib import Path
from PIL import Image
from equisymbol.reading_session import Session
from equisymbol.visual_language import VisualLanguage
from radial.stream_folio import Glyph

area = Path("evidence/stream-v1/one-model/examples")
model = VisualLanguage.pretrained(device="cpu")
desk = Session(model)
page = desk.open((area / "print.png").read_bytes())
first = page.ask("Who wore a coat?").answer
second = page.ask("What color was the coat?").answer
print(first.spelling().text, second.spelling().text)
print(first.boxes)
Path("evidence.png").write_bytes(first.evidence.framed())

# Replace one proposed mark without requiring a Unicode name.
with Image.open(area / "mark.png") as sample:
    mark = Glyph.from_image(sample)
changed = page.replace(first.left, mark)
again = changed.ask("Who wore a coat?").answer
assert changed.glyphs(original=True) == page.glyphs(original=True)
assert changed.replace(first.left, None).glyphs() == page.glyphs()
returned = desk.open(changed.glyphs().framed())
assert returned.glyphs().cells == changed.glyphs().cells
```

The loader requires the [local model files](../visual-language/). The session also accepts typed text, native token pieces, framed PNGs, individual pictures and separated glyph streams. Use `page.complete([0, 2], pictures_only=True)` to predict two covered positions, or `page.write(question, maximum=48, pictures_only=True)` for free writing. These use the working pictures. Reopening a framed export preserves the individual glyph images but discards the earlier optical uncertainty and source coordinates. The quotation reader accepts up to 960 combined positions. A selection is a proposal and need not answer the question.

## What the original checkpoints returned

For the published 26-position page, both the local release and the Interaction reader selected **The baker** for the first question and **baker** for the second. The pictured color is red. The displayed region is authentic in both cases, but only the first selection answers its question. The mark in the example had no spelling in the returned answer. Removing the edit recovered the original answers and scores.

On English and Chinese examples, each checkpoint returned the same region and spelling for type, token pieces, separated glyphs and the framed image. Both matched their original free writing and drawing calls. The camera returned 26 measured rectangles. Cropping the original pixels at each rectangle reproduced the stored glyphs. Labelling the replacement picture as Z had no effect.

The initial CPU run failed when the visual matching routine received unequal probabilities at two occurrences of the same question glyph. Computing a dot product per occurrence produced a maximum discrepancy of 0.00003809. Sharing the inner product once per distinct visual class and then gathering by position eliminated the difference on both questions. The strict probability check remains in place. These two examples check data flow and numerical consistency. They provide no estimate of general reading quality.
