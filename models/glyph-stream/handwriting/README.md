# Drawing boundaries

The [page layer](../../../radial/stream_hand_page.py) detects separations between lines and between drawings on a line. It assumes a high-contrast page, separated characters, horizontal lines, and left-to-right order. It does not identify the language. There are no mandatory crop or count arguments.

```python
from PIL import Image
from radial.stream_hand_page import Splitter
from radial.stream_hand_reader import Sheet
from radial.stream_folio import Folio

cut = Splitter.load('models/glyph-stream/handwriting/gaps.npz',
    expected='fa78407e31bd814e0befa90b5b9b2cb37687a91aba976a0731c7538577031086')
page = Sheet.read(Image.open('page.png'), cut)
print([(g.line, g.box) for g in page.original.cells])
if len(page.original):
    data = page.original.framed()
    assert Folio.read(data).fingerprint == page.original.fingerprint
    with open('drawing-stream.png', 'wb') as file:
        file.write(data)
```

A two-hidden-layer network decides which empty projection runs are boundaries. It uses widths, ink density, overlap, position and surrounding gaps measured relative to the page's occupied bands. With 3,793 parameters, feature moments and the selected operating point it takes 18,311 bytes. The page stores the original color and alpha of each accepted rectangle. A separate mask carries the page polarity into the optical layer. This matters for tight crops of dots and thick strokes. Cropping first and estimating polarity from the edge of each crop left 12 of 2,740 development drawings blank and changed another 22. The page mask with a one-pixel margin recovered all 2,740 normalized views. Standalone framed streams assume dark ink on white for recognition. The original pixels always survive.

## Development measurement

We [specified the page generator and choice](../../../evidence/stream-v1/atlas/pages-plan.md) before training. We used 1,500 synthetic layouts from 25 [Omniglot](https://github.com/brendenlake/omniglot/tree/057f034baf2ecb8530bc5710e5a23584d2a519cc) background alphabets. We chose operating points on 200 additional pages drawn from the other five background alphabets. The counts below require exactly one drawing per crop, with all its ink. A complete page also requires the right order and line numbers for every cell. These are operating-point selection data. They measure boundaries, without testing how the network reads a glyph.

| Layout | Gap threshold | Learned cuts | Surplus crops with learned cuts | Complete pages with learned cuts |
|---|---:|---:|---:|---:|
| Original squares | 1,651 / 2,000 | 1,989 / 2,000 | 16 | 92 / 100 |
| Trimmed margins | 1,638 / 2,000 | 1,728 / 2,000 | 284 | 16 / 100 |

Most compact pages contain at least one mistake. Disconnected strokes can look like a pair of separate characters. Cursive writing, unbroken ink, natural reading order on multilingual pages, and complex perspective require other evidence. See the [development grid](../../../evidence/stream-v1/atlas/gaps.json) and [independent reload and polarity check](../../../evidence/stream-v1/atlas/geometry-check.json). Reproduce in a clean working tree with the original [archive pins](../../../evidence/stream-v1/atlas/sources.json) and fresh output paths. Run `python -m research.train_stream_hand_page` on CPU. Evaluation uses the stored decision and never calls the training script.
