# Reading a sign without inventing a character

[![A cuneiform sign, an Egyptian hieroglyph, a rare Han character and five homographs in their original image frame](ink-only.png)](ink-only.eqg)

The last three letters in this row are Latin A, Greek alpha and Cyrillic A in the typed input. Once drawn in the same face they give the **same pixels**. The two water signs are also identical. A reader who sees only this image cannot tell which of those alternatives the author typed. Each picture still has an address. It can move, repeat or return in an answer.

Open the [workspace](../desk/README.md) with `--outlines`. Drop in the [exact input PNG](exact-ink.png) or its [portable file](exact-ink.eqg). **Render as images** makes a second [PNG](ink-only.png) and [portable file](ink-only.eqg). In the second version, only the first three enlarged signs have unique readings. **Use exact readings** projects those three signs to ordinary words and keeps five ambiguous positions in the local picture bank. The spaces in both versions have the usual visible cell boundaries. [Browser replay](desktop.json)

[![Three unique readings and five ambiguous positions in the working application](desk-outline-check.png)](desktop.json)

## Which positions can be typed again?

The [index](../../../models/glyph-stream/impressions/manifest.json) covers 124,770 individual letters, numbers, punctuation marks and symbols from 52 installed font faces. It draws an isolated glyph at 52 pixels per em, fits the complete mask inside a 64-pixel square, and checks dimensions and all RGBA bytes before offering a reading. A hash prefix only narrows the search. The radius of the match is zero. The separate [camera](../capture/README.md) handles changes in font, angle and scale.

| Relation to the original 32-pixel alphabet | Unique reading | Multiple readings |
|---|---:|---:|
| Already drawn as a character | 28,108 | 425 |
| Previously shown as a hexadecimal code | 94,976 | 1,261 |

A second renderer [checked](pixels.json) all 124,770 drawings, including 804 groups of aliases. Each one-byte perturbation outside the printed rectangle was rejected. The [new index and manifest](build.json) occupy 1,638,515 bytes alongside 81,541,576 bytes of installed fonts. No font files are bundled. The renderer adds no learned parameters. Presence in a font does not certify a historical form, a translation or even a unique reading outside this inventory.

For a fixed renderer, the number of distinct rasters bounds the number of scalars recoverable by any deterministic single-valued inverse. It may choose one representative from each group and make mistakes on the others. We impose the stronger requirement of a correct answer whenever the reader assigns a scalar, for *every* possible source scalar. A group with two different labels then admits no such assignment. The maximum domain consists exactly of the singleton groups. There were 123,888 distinct rasters and 123,084 singleton groups. Context can make a reading more likely. It cannot turn identical pixels into a unique encoding.

## Measurements and use

The [complete transport check](transfer.json) used 975 frames through each of two vocabularies. The lossless text setting kept the original spelling wherever an isolated outline was ambiguous. Decoding produced exactly the original 423,026 native or 324,425 Qwen content addresses. This is a check of the two tokenizers. On eight additional prompts, native continuation after typing, uploading the PNG or loading the mixed file yielded identical token IDs, stop decisions and answer pixels at update 57,344. That test checks invariance, without grading the meaning of the continuations.

The first photographed sign on training tablet P239304 also survived a frame mixed with recognizable words. A separate [three-cell strip](desktop.json) placed a scaled view of that sign between two exact glyphs. The workspace recovered the middle pixels before and after projecting both neighbours. The strip uses a fixed height and pitch of 64 pixels, with at least two different anchors occupying half the cells or more. A single exact glyph is accepted alone. This strip check used a constructed layout. Real scans go through a separately trained detector.

```python
from radial.stream_actions import Spellings, Alphabet
from radial.stream_codec import StreamCodec
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_unframed import Reader

codec = StreamCodec.load("models/glyph-stream/bytes.json")
joint = Joint(Alphabet.native(Spellings(Tiles.load()), codec))
reader = Reader.load(joint)
view = reader.inspect("𒀭 𓁹 𡚾 水 ⽔ A Α А", pure=True, all_letters=True)
raw_png = view.framed()
returned = reader.inspect(raw_png)
print(returned.projection.ambiguous)
print(returned.reading.project())
assert returned.visual.fingerprint == view.visual.fingerprint
```

For generation, attach `Reader.load(model.joint)` to the [unified model](../../../radial/stream_unified.py), then call `reader.decode(model, raw_png)`. The returned `answer.visual` is the actual output stream, `answer.framed()` saves its pixels, and `answer.reading` is the optional lexical view. The plain language branch sees a placeholder at a local picture position. Pass a separately trained visual writer when it needs to select such pictures. A one-character-at-a-time renderer excludes ligature shaping, clusters and contextual forms. The PNG carries no transcription or font metadata. Recovery of these specific outline readings requires the pinned renderer. The raw pixels remain readable without it.

[Registration](plan.md) · [Build](../../../research/stream_outline_index.py) · [Independent renderer](../../../research/check_stream_outlines.py) · [Transport](../../../research/replay_stream_visible.py) · [Browser verification](../../../research/check_stream_outline_desk.py)
