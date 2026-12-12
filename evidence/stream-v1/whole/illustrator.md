# Returning a picture with no character code

The [drawing reader](../../../radial/stream_illustrator.py) takes an unmarked scan and a question in English or Chinese. It locates a column of forms and builds a temporary set of possible outputs from the page itself. A convolutional question encoder reads the pixels of the request. The head assigns probability to ordered sequences of crops, including the empty sequence. A choice of pictures can be the entire answer. The reader has no built-in dictionary of questions or stage names.

## Running the reader

These examples assume the locally licensed optical and plate weights at the paths in the [camera manifest](../preview/camera.json), [chart manifest](../book-plates/mount.json) and [query fit](fit.json). The source books and restricted weights stay on the research workstation. A public checkout suffices to try the [mixed file format](../../../tests/test_stream_exchange.py).

```sh
OMP_NUM_THREADS=1 python -m radial.stream_illustrator page.png --ask "Can I see the seal script?" --out result
OMP_NUM_THREADS=1 python -m radial.stream_illustrator page.png --question-image request.png --head search --out comparison
```

Use new output directories. The full reader uses the second fit. The search option uses the first fit and the same answer probabilities as the second reader. The [comparison](README.md) includes both approaches and shows their sensitivity to wording. Questions are limited to 256 cells. This is an illustrated-chart specialist evaluated on two books of related design.

The JSON gives a status, positions in the rectified scan, the probability calculation, hashes and separate optical guesses about the heading and period labels. A response can have no column, a search that reached its limit, a predicted empty answer, or one or more selected drawings. A user can inspect each original drawing as a PNG. The framed answer images preserve their original resolution and can travel back through the camera. The projection string uses U+FFFC for a picture without an exact letter. Several different drawings can have identical projections.

```python
from pathlib import Path
from radial.stream_illustrator import Illustrator
from radial.stream_exchange import loads

reader = Illustrator.load()
page = reader.bind(Path("page.png").read_bytes())
answer = page.ask("Can I see the seal script?")
answer.write("new-answer")
tape = loads(Path("new-answer/answer.eqg").read_bytes(), reader.joint)
cells = reader.joint.read(tape).cells
assert cells == answer.visual
```

To use one already running model, pass `books=True` to [Model.load](../../../radial/stream_unified.py), then call `Illustrator.attach(model)`. It shares the optical weights and carrier with the language model. A captured chart can be passed straight to `bind`. To intervene on the scores before address selection, pass a transformation `edit(field)` to `ask`. Intervened decisions require separate evaluation.

## Carrying a new sign between models

The [binary .eqg format](../../../radial/stream_exchange.py) holds the vocabulary digest, the surface and local-bank digests, explicit error-correcting factor words and one compressed RGBA rectangle for each distinct unencoded shape. Repeated uses address one rectangle. It carries no guesses or hidden transcripts. A decoder verifies pixel and vocabulary identities and checks the reconstructed sequence. Digests can detect corruption. Authentication of the sender needs a separate trust mechanism. Framed PNGs also work when the receiver uses a different vocabulary.

## Replay on one CPU core

All 2,816 questions over 64 source pages were replayed with the two typed readers and with photographed questions rendered in other fonts for the full reader. All 8,448 calls reproduced the original answers, including **1,095 empty answers**. All 14,521 returned picture occurrences matched their source pixels in the oriented scans, the archived PNG files and the restored .eqg streams. No label accuracy was inferred from this replay. On the first new page, asking for one form returned two in the full typed condition. Both pixels and selection errors survived transfer. The same head read one picture from the photographed wording. The earlier weights returned one for the typed wording.

Median scan and binding cost was 536 ms. Subsequent typed requests took 8.54 ms with the full head or 8.19 ms with the earlier head. The rendered question image took 87.7 ms with the full head. These times exclude file export. Median .eqg size was 4,974 bytes across all answers, including empty ones. Three fresh processes through disk output took 2.30–2.99 seconds. The standalone optical and selection components contain 7,161,110 fitted numbers. Neither the language decoder nor Qwen is needed to select drawings.

A deliberate change to the orthogonal field forced the first drawing on each of the 64 pages. A shared language model also read back the first answer by four paths, including a reconstructed tape and a framed PNG. These test the intervention and transport interfaces. The [accuracy study](README.md) uses unmodified model decisions.

[Replay code](../../../research/replay_stream_illustrator.py) · [Measurements](illustrator.json) · [Selection rule](likelihood.md)
