# A page of pictures between the camera and the writer

A caller can put a drawing between two words, keep an unlabelled crop in the middle of a page or feed a previous reply back as part of the next question. The page contains the colour samples, dimensions and order of the cells. In a separate index, each part points back to its source. No provisional spelling, separator between parts or path is added to the pictures.

```sh
python -m radial.glyph_input --text 'How did ' --image page.png --text ' change?' --packet --output first
python -m radial.glyph_input --text 'Compare ' --stream first/input.html --glyph sign.png --output second
```

Use a fresh output directory. The HTML is self-contained. An exported frame or an EquiSymbol packet also works as input. The explicit glyph option takes an already isolated impression. The page camera chooses its own boundaries. It uses a trained optical alphabet internally, so a bad cut is possible even when no letters are requested.

## What the camera needs

The [fixed comparison](protocol.md) covers 144 ordinary inputs, 144 degraded inputs and 101 illustrated pages with their 101 plain counterparts. Each was read with and without illustration detection. The smaller reader drops the language codec and rendering assets. The smallest reader also replaces a second optical pass for line breaks with the line recognizer's provisional decisions.

| Reader | Model files (bytes) | Parameters | Identical plain streams | Identical detection streams | Seconds per 16 pages |
|---|---:|---:|---:|---:|---:|
| Original | 36,127,912 | 6,964,356 | Reference | Reference | 35.68 |
| Compact | 28,561,895 | 6,964,356 | 490/490 | 490/490 | 38.31 |
| Line only | 17,387,475 | 4,176,943 | 484/490 | 484/490 | 11.87 |

The compact path reproduced all 141,482 cells from the plain reader and all 141,479 cells with detection, including 145 inserted pictures. The line-only path changed six breaks in each condition. The registration required both exact agreement and a warm median at least as fast as the original. The original camera remains selected. Times include both outputs on one CPU core over five alternating passes. Ranges overlap for the first two readers. The first-page processes finished in 4.45, 5.56 and 2.27 seconds. These are engineering comparisons against archived predictions. They measure consistency, including any errors in those predictions.

[Page checks](checks.jsonl.gz) · [Timings, file inventory and decision](result.json)

## Does a mixed question survive another turn?

In the [separate integration test](mixed/protocol.md), 16 inputs contributed 4,588 cells, including four inserted pictures. With Chinese and English surrounding text, 5,164 cells survived in each order. Reopening the page, its frames and the optional EquiSymbol packet preserved the pictures exactly. Eight fresh command calls tested the first and last inputs and a 23 × 19 translucent drawing with colour under zero opacity. Reusing the HTML or the packet inside another question gave the same visible stream in both cases. A successful round trip does not establish comprehension or recover an image detail already lost at segmentation.

[Input, return and command checks](mixed/result.json) · [Camera code](../../../../radial/stream_image_input.py) · [Assembly code](../../../../radial/glyph_input.py)
