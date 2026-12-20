# From a picture to individual marks

[Open the reader](../visual-input/) · [Write directly with pictures](../mixed-reading/examples/) · [How the camera works](../../../equisymbol/visual_dialogue/perception.py) · [How we test the different readings](protocol.md)

You can start with a sentence. The reader turns it into anonymous glyphs and can read back a spelling when the pixels match the alphabet exactly. A visible answer can be used again, even if its interpretation was wrong. With the local weights installed, start the browser from the repository root.

```sh
python -m equisymbol.reading --device 0 --replay
```

Open [the local reading room](http://127.0.0.1:8193/) while it is running. Type or use **Open question** for an EQG file, a token file or a photograph. Use **Add page** for a separate source. A picture needs no boxes or transcription. The camera finds word regions, preserves their positions and the background, and estimates the reading order and individual marks. The answer is another glyph stream.

After a picture, open **Character cuts**. The check box shows the inferred boundaries on the straightened image. The coverage is the share of detected ink inside the cuts. It tells you nothing about the accuracy of a reading. You can download two distinct streams.

* **Save original cuts** gives the proposed rectangles in reading order and the inferred separators. These are pixels from the straightened image. A rectangle may contain two characters, part of a character or something other than writing.
* **Save proposed glyphs** gives the optical network's best spelling rendered in the reader's alphabet. The prediction can substitute or omit a character. **Use as question** lets you inspect its effect. The original pixels remain available.

**Save question** preserves a photographed question with its positions and paper. The individual marks alone do not reconstruct the scene. Keep the complete question for diagrams, unknown scripts and historical forms.

## Use a single interface

```python
from pathlib import Path
from equisymbol.reading import open_reader
from equisymbol.visual_dialogue import reading

with open_reader(device="0", replay=True) as reader:
    a = reader.ask("How do the English words write and rewrite differ?")
    b = reader.ask(a.glyphs)
    picture = Path("question.png").read_bytes()
    eye = reader.observe(picture)
    if eye.marks is not None:
        print(eye.marks.spelling())
    c = reader.ask(eye.item)
    Path("answer.eqg").write_bytes(c.glyphs.payload)
    # Read only the saved marks. No previous answer text is needed.
    restored = reading.restore({"glyphs.eqg": Path("answer.eqg").read_bytes()})
    print(c.result.answer.stop, restored.inspect())
```

The first two calls work without a picture. For a single command use fresh destination directories.

```sh
python -m equisymbol.reading --device 0 --text "What is a syllable?" --out first
python -m equisymbol.reading --device 0 --glyphs first/answer.eqg --out again
python -m equisymbol.reading --device 0 --image question.png --out sheet
```

In `sheet`, inspect `question.png` and `question/plane.png` together with `question/crops.eqg`, `question/proposed.eqg` and the locations in `reply.json`. The last two streams are present only when available. Compare `decisions.eqg` before final assembly with `answer.eqg` and `answer.png`. Coordinates in the optical record refer to the straightened plane. Use the positions in the original page packet for the source photograph.

## What the writer sees

The default preserves the original positioned picture for inference. Character analysis is automatic on a separate question or page. A bounded extra scan covers images up to eight million pixels, with sides between 8 and 8,192 pixels. Outside these limits, or if the optical weights are missing, the ordinary picture path remains available. Pictures inserted within text retain their original sequence and high-resolution visual route. Ordinary typed questions do not load the character reader.

For an experimental comparison, `--print-mode marks` reads only the proposed symbols and `--print-mode together` presents the original question picture alongside the proposed reading. `--print-mode choice --selector PATH` selects a single route in advance using a locally fitted selector. These settings apply to a separate photographed question at the start of a conversation, without an attached reference. No safe spelling means the question remains a picture. `--print-mode off` skips character analysis and keeps the region detector. Earlier [browser measurements](https://github.com/lachlanchen/EquiSymbol/tree/8a4d5d9f/evidence/stream-v1/mixed-reading) predate the character reader in this interface.
