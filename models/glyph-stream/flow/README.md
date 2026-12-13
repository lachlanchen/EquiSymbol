# A reading that preserves the page

Use the CPU reader from the project root. The example [image](../../../evidence/stream-v1/flow/browser/page.png) contains two paragraphs in English and Chinese. On a browser that supports the two fonts, the [interactive version](http://127.0.0.1:8180/read?example=paper) also lets you type a replacement, render the page locally and send only the raster to the camera.

```sh
python -m pip install -r requirements-stream.txt
python -m radial.read_lines evidence/stream-v1/flow/browser/page.png --method learned --output first-reading
```

For scans of your own, use a new output directory for every run. The reader locates lines and cuts the original page into rectangles without a supplied grid. A [small network](../../../evidence/stream-v1/flow/fit.json) estimates which camera separators represent a paragraph break, a word space or a direct continuation. This has been evaluated on horizontal typeset pages. Complex layouts, illegible scans, historical writing and truly new shapes can defeat the recognizer.

| Output | Contents |
| --- | --- |
| `original.eqg`, `original.html` | The original glyph stream including the camera's synthetic separators |
| `reading.eqg`, `reading.html` | The proposed reading, with unassigned shapes still present as images |
| `reading.json` | Proposed letters, scores, positions in the original stream, removed separators, boxes and image digests |

Open either HTML file offline to see pixels without a font or a text decoder. Both streams allow re-entry in the local workbench. Keep the input scan for page-level reconstruction. The two glyph streams preserve cells and their positions, including color and alpha, but the camera may miss marks or combine several shapes into one. Coordinates in the JSON refer to the oriented and deskewed plane. Each box uses left, top, right and bottom pixel edges. Indexing starts at zero. `null` in `characters` means that a picture occupies that position.

```python
from pathlib import Path
from radial.read_lines import Reader

reader = Reader.load()
scan, proposal = reader.read(Path("page.png").read_bytes(), method="learned", confidence=0.95)
payloads, report = reader.archive(scan, proposal)
for where, spelling in zip(report["positions"], report["characters"], strict=True):
    if spelling is None:
        original = scan.folio.cells[where]
        print(where, original.digest)
```

A high score can still be wrong. At the default threshold of zero the reading accepts every available guess. The option `--confidence 0.95` keeps lower-scoring marks in picture form. Use `--method camera` for the original line breaks, `space` or `join` for the constant controls, and `learned` to apply the trained decisions. Choices are local to camera separators. No original rectangle can disappear when two lines are joined.

### Which camera runs?

* **print**, the default, includes the [small-print recognizer](small-print.safetensors) and the [spelling prior](../../../evidence/stream-v1/forms/letter-prior.json). It uses the public model assets with no causal language weights. The prior is a table of 531,441 quantized bytes. The recognizer has 4,044,182 learned parameters including the shared line network. The break predictor adds 7,811.
* **base** restores the earlier 3,818,412-parameter reader. Its [deployment check](../../../evidence/stream-v1/flow/deployment.json) reproduced the full camera's text on only 9 of the first 26 printed pages.
* **studio** adds the workstation's separately installed historical sign models to the print camera. If these assets are unavailable the command fails explicitly. The [comparison](../../../evidence/stream-v1/flow/deployment-studio.json) counts all 6,923,265 camera parameters.

All three versions read the same public boundary weights. The [measurement](../../../evidence/stream-v1/flow/) reports complete-page accuracy and disagreement with the camera used in the experiment. Code and file sizes for deployment exclude Python and installed dependencies. Neither the language assistant nor the illustrated dictionary is required for this command.
