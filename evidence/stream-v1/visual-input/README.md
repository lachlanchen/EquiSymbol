# An editable glyph stream on both sides of the reader

[Open a conversation](room/) · [Implementation](../../../equisymbol/reading.py) · [Plan](protocol.md) · [Results](result.json) · [GPU replay](../visual-replay/) · [Consult a book](../consultation/visits.md)

**You can start by typing.** A question, a series of token IDs, a picture and an edited glyph stream all use one reader. The output contains the marks, their boundaries, the feedback to the model and the stop. The text view can be absent. A flat EQG file carries the glyphs. Returning a page with its exact layout also requires the positions and the paper left after lifting the regions.

```python
from pathlib import Path
from equisymbol.reading import open_reader
from equisymbol.visual_dialogue.reading import restore

with open_reader(device="0", replay=True) as reader:
    first = reader.ask("Translate into Chinese: The last train leaves at seven.")
    Path("answer.eqg").write_bytes(first.glyphs.payload)
    again = restore({"glyphs.eqg": Path("answer.eqg").read_bytes()})
    follow = reader.ask("What time did the train leave?", page=again)
    files = Path("evidence/stream-v1/visual-input/room/predict")
    page = reader.ingest((files / "math.png").read_bytes())
    from_ink = reader.ask(restore(page.assets()))
```

Use the [local installation](room/#try-it-locally) with the trained prediction weights. To use the original Qwen3-VL-2B-Instruct weights specify `model="untouched"`. Use `device="cpu", replay=False` without CUDA. For the browser run `python -m equisymbol.reading --device 0 --replay` and visit [the local reader](http://127.0.0.1:8193/). Add `--books expanded` where the illustrated collection is installed. A question needs no library. Reading a book requires an explicit action.

## What changes when one glyph changes?

The inputs in [these four pairs](edits.md) were written for this demonstration. After saving the first question as glyphs we substituted a single glyph in memory and asked again. Follow the links to inspect the complete questions, raw answer marks, PNGs and model decisions.

| What changed | First reply | Second reply | Followed both requests exactly |
|---|---|---|---|
| Locker 734 to 784 | [Locker 734](examples/edit-0-0/) | [Locker 784](examples/edit-0-1/) | No, extra word |
| Morning platform C to H | [C](examples/edit-1-0/) | [H](examples/edit-1-1/) | Yes |
| Lecture 周三 to 周五 | [周日](examples/edit-2-0/) | [周日](examples/edit-2-1/) | No, Sunday was the other event |
| Destination 杭州 to 苏州 | [杭州](examples/edit-3-0/) | [苏州](examples/edit-3-1/) | Yes |

![First request](examples/edit-3-0/question.png)

![First answer](examples/edit-3-0/answer.png)

![One glyph changed](examples/edit-3-1/question.png)

![Second answer](examples/edit-3-1/answer.png)

When an unlabelled historical drawing replaced the first character of the city, the input retained the drawing and went through the visual encoder. The response named the other person's city. Keeping the pixels was sufficient for transmission. Recognizing the drawing and binding it to a person would require more evidence.

## What reached the transformer?

The [receiver](../../../equisymbol/visual_dialogue/reading.py) strips character labels. It can recover the spelling of a flat question by matching every glyph to the public alphabet and checking the tokenizer round trip. A photograph or a page with measured positions always goes through vision. An unrecognized glyph does too. Passing `sight=True` requests this path even for a typed question. The internal word detector can return a region containing several letters or no regions at all. The remaining page still reaches the model.

* [Input check](projection.json). Text, two supported token vocabularies and saved EQG questions recovered the original model inputs on 1,484 of 1,484 requests. Six of 392,139 cells on two questions were explicit code tiles. One instruction could not be printed by the selected font. All 1,483 available pictures survived detection, export and reassembly with the same pixels and model inputs, including patch values and positions. The detector found 81,255 regions. Images with measured geometry used 103,948,249 bytes in aggregate versus 56,912,193 for the original files. This representation retains editable content at a storage cost. The vision encoder still sees the full reconstructed picture.
* [Free answers](individual.json). On the first four eligible requests from each of three tasks, new individual replies agreed on all 12 between text, native tokens and the saved stream. They also agreed on all 12 between original pictures and reopened positioned streams. The check includes raw and visible glyph files, feedback and stop. Eleven replies per input type completed. Only seven of twelve replies in **each** view matched the earlier batched execution exactly. The method guarantees neither independence from batch shape nor agreement between the typed and photographed versions of an utterance.
* [Task performance](../visual-retention/). The 8,901 earlier generations came from three models and two presentations. We checked the earlier packets and transferred the scores where inputs matched. For the prediction update this gives 410 versus 833 strict science answers of 1,170, 139 versus 19 maths answers of 250 and 30 versus 23 instruction passes of 64, in typed and printed order. The unprintable case still counts against the reader. None of these scores represents a second, independent test.

The projection check took 223.1 s on one CPU core. The 60 single-request runs plus eight edited requests and one drawing insertion took 87.6 s including restoration on one RTX 4090 D, with 4.38 GB peak allocated and 14.10 kJ measured across the board. The model has 2,127,532,032 backbone parameters, a 6,225,920-parameter update and a 16,205-parameter page detector. The [next comparison](../reading-ahead/protocol.md) asks whether predicting a representation of the answer before writing helps a smaller update.
