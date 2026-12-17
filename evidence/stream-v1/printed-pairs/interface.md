# Ask from another image

[Design](protocol.md) · [Command](../../../equisymbol/photographs.py) · [Paired visual comparison](../../../equisymbol/printed_pairs.py) · [Checks](examples/checks.json)

Here the page and the question are two separate images. The camera finds the rows and individual marks of each. Select **Point** to use the camera's best reading of each question mark when comparing runs of ink. **Paired** also considers alternative readings. Both preserve original pixels and return a contiguous region of the page. The mass assigned to the region is a model score. Its calibration is unknown.

These four short examples were written to exercise the interface. The pages are typeset. The questions use a second typeface and have been reduced, resampled and compressed. The two methods returned the same words here. The first question in each language was also run through each command in a fresh process. This is a check of operation. The [accuracy experiment](protocol.md) has different documents and separately saved predictions.

![English page](examples/en/page.png)

| Question image | Page evidence | Model's working glyphs |
| --- | --- | --- |
| ![Where did Asha leave the blue coat?](examples/en/question-1.jpg) | ![the library](examples/en/point-1/evidence-preview.png) | ![the library](examples/en/point-1/answer-preview.png) |
| ![Where did she take the red scarf?](examples/en/question-2.jpg) | ![the garden](examples/en/point-2/evidence-preview.png) | ![the garden](examples/en/point-2/answer-preview.png) |

![Chinese page](examples/zh/page.png)

| Question image | Page evidence | Model's working glyphs |
| --- | --- | --- |
| ![小陈去了哪里？](examples/zh/question-1.jpg) | ![南京](examples/zh/point-1/evidence-preview.png) | ![南京](examples/zh/point-1/answer-preview.png) |
| ![小徐去了哪里？](examples/zh/question-2.jpg) | ![北京](examples/zh/point-2/evidence-preview.png) | ![北京](examples/zh/point-2/answer-preview.png) |

## Use the training installation

From the repository root with the local [Bound export](../visual-phrases/reading-room.md), the project dependencies and a C++17 compiler installed, run

~~~sh
model=.local/stream-v1/visual-phrases/bound/model.json
pin=93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc
here=evidence/stream-v1/printed-pairs/examples/zh
python -m equisymbol.photographs "$here/question-1.jpg" "$here/page.png" \
  --manifest "$model" --sha256 "$pin" --mode point --codes --output my-reading
~~~

Both images together must fit 960 detected marks. A run writes to a new directory. It stores the original cuts as well as the camera's proposed shapes, the selection and the half-open interval of page positions in `result.json`. The previews normalize mark sizes. Numbered PNG frames preserve the underlying rectangles. With `--codes` a fully readable answer also gets a native token projection and an EquiSymbol packet. If any mark lacks a name the frame survives without a token string. A word answer comes after image selection. Neither the native tokenizer nor the packet participates in the match. Omit `--codes` for just the pictures. Model weights and the evaluation set stay on the training installation.

## Reopen just the images

The published examples include Point's selected frames. With repository libraries installed, this does not require model weights.

~~~python
from pathlib import Path
from radial.stream_folio import Folio
from radial.stream_symbols import decode

folder = Path("evidence/stream-v1/printed-pairs/examples/zh/point-1")
original = Folio.read((folder / "evidence-0000.png").read_bytes())
working = Folio.read((folder / "answer-0000.png").read_bytes())
ids = decode((folder / "answer.walsh").read_bytes()).ids
print(len(original), len(working), ids)
~~~

The [replay](../../../research/printed_pairs/examples.py) checks that all question and page frames recover their recorded fingerprints and that the selected glyphs in both views match the recorded interval. It also checks every token against the reopened packet. Startup, inference, serialization and four new processes took 45.4 seconds together on one CPU core. This is a combined verification time. No speed result is transferred from typed questions.
