# Return a picture even when the name is uncertain

A computer font can display a recognized character. Many manuscripts have
two different drawings for one character and many marks have no known
name. The [camera](../../../../../radial/stream_brush_carrier.py) carries
a hypothesis and the physical specimen in one editable array. It can
read the array without a link to the original photograph.

## What a caller receives

```python
from pathlib import Path
from PIL import Image
from radial.stream_brush_field import DeferredReader
from radial.stream_brush_carrier import Camera

pin = "3e9d76aff465c4a960e052949e051d0add7f684a2fc406d070f62ceb293e2ace"
model = Path(".local/stream-v1/handwriting/character/export/reader.json")
camera = Camera(DeferredReader.load(model, pin), pin)
with Image.open("glyph.png") as im:
    x = camera.forward(im)

view = camera.layer.inspect(x)
view.reading.glyph.original().save("specimen.png")
print(view.reading.text, view.reading.decision, view.reading.guesses)

# On a nonblank glyph, force a different interpretation, then undo.
if len(view.reading.guesses) > 1:
    y = camera.layer.intervene(x, view.reading.guesses[1])
    assert camera.layer.inspect(y).reading.decision == "edited"
    assert (camera.layer.intervene(y) == x).all()
```

The example needs the local research weights. A missing text reading is a
normal result. The user can send the full returned glyph to the language
model through the [shared stream](../../../../../radial/stream_tape.py).
An explicit choice changes a hypothesis. The image under it stays intact.
The checksum detects a damaged transfer. Anyone can make a new checksum,
so treat external files as imported data.

## What the field preserves

Write the integer logit and data array as \(v\) and apply the unnormalized
Walsh matrix \(H\). The first 24,956 coefficients are the rounded character
scores in units of 2⁻³⁶. The other 40,580 positions hold a versioned raster
record with exact RGBA channels, including hidden colour at zero opacity.
Additional blocks carry no scores. An individual mark can contain up to
1,048,576 pixels. Cropping and any change of orientation precede this
boundary. It preserves dimensions and pixels, excluding file metadata and
the original JPEG or PNG compression.

Each inverse butterfly maps \((a+b,a-b)\) to \((a,b)\) by exact integer
halving. The decoder rejects bad parity. For class \(i\) an intervention
adds \(96·2^{36}H e_i\) to the activation. It moves one recovered
coefficient, leaves the raster untouched, and exceeds the largest possible
64-point difference between the bounded original logits. The resulting
range is disjoint from ordinary scores. Removing the same direction
recovers every original coordinate.

[Lean source](../../../../../research/formal/StreamTileWire.lean) ·
[15 checked statements](../../../theory/tile-wire.json) ·
[adversarial tests](../../../../../tests/test_stream_brush_carrier.py)

The proofs cover the integer map, bounds and the effect of changing a
coordinate. They assume bounded inputs. Python parsing, byte packing and
classifier predictions are tested separately.

## Two different tests

The [registered replay](plan.md) uses the [same handwriting
set](../../transfer/reading/) and its original recognition results. On
7,020 inputs, all 7,020 complete arrays returned exactly through the
file projection. Accepted readings (3,329), uncertain readings (3,650),
group detections (41) and all top-five lists agreed. All 7,020 forced
class changes and reversals were exact. The largest change in any
unmodified score was 7.28 × 10⁻¹². There were 1,478 distinct winning
labels each shared by at least two different rasters. A label alone would
lose those distinctions.

A typical 256 × 256 RGBA specimen took 262,144 bytes. Its expanded
signed field took 524,288 bytes and the median file took 219,960.5 bytes.
On one CPU, median post-encoder assembly took 4.93 ms, inspection 6.57 ms
and file restore plus reconstruction 4.90 ms. The encoder and score
projection took 127.54 s across all batched images. This format favours
exact intervention. The [smaller format](compact/plan.md) tests whether
the receiver can reproduce the same activation by sharing the weights.

A second [downstream replay](scripts.json) used three [live browser
downloads](../../../desk/camera.md) and two original
[Kyoto head photographs](https://github.com/lachlanchen/ImagizedLanguageModel/tree/main/references/evidence/seal_gloss_meaning_source).
The table separates automatic decisions from pixel recovery. A speculative
Chinese label for a sign on a clay tablet deserves particular caution.

| Source | Exact pictures | Accepted proposals | Uncertain | Group |
| --- | ---: | ---: | ---: | ---: |
| Heji 2 rubbing | 5/5 | 2 | 3 | 0 |
| P334926 clay | 173/173 | 1 | 156 | 16 |
| Vertical print | 465/465 | 249 | 213 | 3 |
| Kyoto seals | 2/2 | 2 | 0 | 0 |

The native mixed writer received only the reconstructed cells and the
request. It returned the first picture, the first four in order, those
four presented in reverse order and the first without an accepted label
from each source. The two seal photographs used pairs and had no
unassigned example. All 15 outputs matched exactly and ended with EOS.
These are literal return requests. No translation, palaeographic
identification or account of a character's history was graded here.

[Results](result.json) · [Handwriting replay](../../../../../research/replay_stream_brush_carrier.py) ·
[Cross-script replay](../../../../../research/check_stream_carrier_scripts.py) ·
[Research-use conditions](../../transfer/preparation.md)
