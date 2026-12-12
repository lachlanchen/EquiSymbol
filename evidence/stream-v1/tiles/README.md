# A visible, editable stream

Replacing just the fourth glyph of the first image produces the second. This is an intervention on the intermediate representation. The [model](../../../radial/stream_agent.py) also accepts ordinary photographs, scans, strings, code points, model symbols and [balanced binary words](../symbol/README.md).

| Input pixels | Raw continuation, step 8,192 |
|---|---|
| ![Chinese question about mountain](input-5.png) | ![A repetitive claim about development](answer-5.png) |
| ![The same question with water replacing mountain](input-6.png) | ![An incomplete and incorrect claim about pronunciation](answer-6.png) |

The PNG edit changed all 16,384 next-symbol logits. The largest absolute difference was 1.65. Feeding the second picture gave exactly the same vector, generated IDs and step probabilities as typing the changed string. Neither output explains a character's origin. This checkpoint predates instruction training and dictionary access. Every example reached its 32-symbol limit.

## The transport

The graphic consists of horizontal rows of 32 × 32 cells. A space is white. A bent return mark means a newline, and a small grey cross fills unused positions at the end. The fourth cell above is at pixel coordinates [96,128) horizontally and [0,32) vertically. An otherwise unsupported or ambiguous scalar appears as six visible hexadecimal digits inside a grey frame. This makes the spelling inspectable even when no unique letterform is available. No characters are stored in image metadata. The grid is one way of moving *decoded* text. Preserve the original decoder IDs separately to study alternative segmentations and invalid byte endings.

[The palette](../../../models/glyph-stream/tiles) occupies 7,390,027 bytes with its manifest. It adds zero trainable parameters. The [inventory](inventory.json) identifies 22,490 distinct ordinary forms among 22,528 optical characters. It uses [Noto Sans CJK](../../../models/glyph-stream/tiles/fonts-noto-cjk.LICENSE.txt) and [HanaMin](../../../models/glyph-stream/tiles/fonts-hanazono.LICENSE.txt). An ordinary space is included in this count.

## Measurements

* Replaced the PNG containers and read every optical character. The six sheets round-tripped all 22,528, including 38 visible escapes.
* Repeated that operation on every Unicode scalar, excluding the surrogate range. All 1,112,064 code points, 4,355,224 model symbols and their character spans matched across 136 sheets. This includes 1,083,529 escapes. Coverage as an encoding does not establish recognition of unfamiliar natural handwriting.
* Eight malformed cases were rejected by strict import. A one-level pixel change, a wholly white image and an extra row each went to the learned image reader automatically. To request lossless import of whitespace alone, pass the returned sheet object or a dictionary with the single key `sheet` and the PNG bytes.
* Across the six examples, 36 replays matched the typed logits and entire generated trajectories. Four also passed through the learned optical path using the [original printed inputs](../preview/README.md). The test used one CPU thread, 167.9 s after startup and 1.29 GiB peak resident memory. The [result](replay.json) includes the original unedited decodes, image hashes, scores, timing and checkpoint address. [Protocol](../tiles-plan.md) · [Recount](../../../research/verify_stream_tiles.py) · [Grid implementation](../../../radial/stream_raster.py)

The intermediate can be extracted and reentered directly. With an initialized `Assistant` use

```python
image = model.visualize("汉字「山」的起源是")
stream = model.inspect(image.png)
assert stream.ids == model.inspect(stream.text).ids
balanced = model.symbols(stream)
assert model.inspect(balanced).text == stream.text
response = model(stream, limit=128)
assert model.inspect(response.sheets).text == response.generated
```

For longer inputs `model.pages(value)` returns a tuple of ordered sheets. The compact path works directly on the symbol addresses. Expanding the optional balanced code uses 4,096 bytes per symbol and is limited to 1,024 symbols per packet.
