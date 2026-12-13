# Visual reading with an editable intermediate layer

A printed page enters as an image. The camera estimates lines and character regions, and a three-block reader proposes one spelling per position. Each original RGBA rectangle stays available. Low-confidence positions can remain pictures through the language interface. The 34,840 supported character addresses use four field coordinates each. An address is a proposal, and high confidence can still be wrong.

From the repository root, with the Python dependencies installed, run

```bash
python -m radial.read_cut_page page.png --output page-reading
```

Use a new output directory. The default threshold is 0.95. Use `--confidence 0` to accept all character proposals as in the [comparison](../../../../evidence/stream-v1/reading-layer/crops/). For ordinary continuous print, [the line reader](../../flow/) is faster in the single-core measurements and usually produces more fully correct pages.

| Artifact | What it preserves |
|---|---|
| `original.html` and `original.eqg` | Original ordered character images at the camera's chosen cut positions, including layout marks |
| `observation.eqr` | 384 floating-point measurements per position, checked against the original stream and alphabet |
| `reading.html` and `reading.eqg` | Language-facing view with the accepted spellings, learned line breaks and remaining picture-only positions |
| `reading.json` | Coordinates, line order, predicted spellings, probabilities, four-coordinate words, source map and hashes |

The HTML sheets are portable image streams. The [decoder](../../../../radial/stream_ink_sheet.py) reads their pixels. A plain text viewer cannot reconstruct the remaining images from the placeholder character. Preserve the original input file if you need the whole photograph. An omitted region outside the camera's chosen cuts cannot be recovered from the stream.

## Reading and changing observations

```python
from pathlib import Path
from radial.read_lines import Reader
from radial.stream_ink_sheet import unpack
from radial.stream_cut_reader import restore
from radial.stream_intermediate import Bridge, open_observations, replace_row

base = Path("page-reading")
stream = unpack((base / "original.html").read_bytes())
eye = restore()
bridge = Bridge(Reader.load().joint, eye)
features = open_observations(stream, eye.digest, (base / "observation.eqr").read_bytes())
first = bridge.interpret(stream, features)
print(first.eyes.letters)
if len(stream) > 1:
    edited = replace_row(features, 0, features[1:2])
    second = bridge.interpret(stream, edited)
    assert first.eyes.original.fingerprint == second.eyes.original.fingerprint
    print(second.eyes.letters)
```

A row change can affect neighbouring hypotheses because the reader uses context. `first.eyes.letters` is the sequence before the separate line break policy runs. A repeated image can give identical values in both rows. The [workbench](../../../../radial/stream_reading_desk.py) also accepts this checkpoint through `--reading-layer 7d0fc21425d2f93b8b239b9eff3c34e628327536a1897093c343d16aeb242bd2`.

## Deployment scope

The four files here total 18,175,255 bytes. This includes the 908,352-parameter stroke encoder, half precision visual reference table, alphabet and 1,371,076-parameter contextual model. The full [isolated installation](../../../../evidence/stream-v1/reading-layer/crops/installation.json) measures 43,281,769 project bytes, excluding Python, PyTorch and other system dependencies. It requires no Qwen weights. This component performs reading and exports glyphs. It does not answer open-ended questions on its own.

All 24 checked impressions from twelve sources reproduced the archived GPU spelling, field words and layout text on one CPU core. There were 10,655 original positions. The median page read took 4.31 s. Four fresh processes verified the public command. Two used the stricter 1.0 threshold, preserving 271 and 293 uncertain positions as images, byte for byte. [Replay code](../../../../research/check_stream_cut_install.py) · [Original weights record](../../../../evidence/stream-v1/reading-layer/crops/cuts-fit.json) · [Study and limitations](../../../../evidence/stream-v1/reading-layer/crops/README.md)
