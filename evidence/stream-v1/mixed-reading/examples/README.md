# One question with pictures between the words

[Browser check](../browser.json) · [Study](../) · [Reader](../../../../equisymbol/reading.py) · [First train note](../../../../equisymbol/sight_ui/examples/train-page-0.png) · [Second note](../../../../equisymbol/sight_ui/examples/train-page-1.png)

Start by typing a question. A picture is optional. **Insert picture** places a picture at the cursor. Use **Add page** for a separate document or **Open question** to load a saved stream. **Save answer · EQG** gives you the actual glyphs, even when the alphabet cannot name all the marks. The visible reply and the marks used during generation are available separately. The browser also offers a text reading of the reply where possible.

[![Ask a question without attaching anything](start.png)](start.png)

## Try the same question

The commands use the local weights, fonts and environment of [the visual reader](../../visual-input/). The measured adapter and private book collection are local to the study. The example packets contain the visible marks. They contain no model weights or reference answer.

```bash
python -m equisymbol.reading --device 0 --replay
```

Open [the local reader](http://127.0.0.1:8193/) on the same machine. The separate library action is available with `--books expanded` when the licensed sources have been prepared. Use `--no-interleave` for the earlier browser.

Choose **Compare two notes**, or download one of the inputs in the table. The first note puts Li Ming on a train to **Wuhan** on Saturday morning. The second puts him on a train to **Suzhou**. The question asks for both destinations in order. We wrote these examples to check a change of order. They do not measure performance on unfamiliar material.

| Question and pictures | Saved input | Complete display | Answer glyphs |
|---|---|---|---|
| English, original | [EQG](en-notes-input.eqg) | [苏州，武汉](en-notes.png) | [EQG](en-notes-answer.eqg) |
| English, exchanged | [EQG](en-reversed-input.eqg) | [武汉 苏州](en-reversed.png) | [EQG](en-reversed-answer.eqg) |
| Chinese, original | [EQG](zh-notes-input.eqg) | [苏州](zh-notes.png) | [EQG](zh-notes-answer.eqg) |
| Chinese, exchanged | [EQG](zh-reversed-input.eqg) | [苏州](zh-reversed.png) | [EQG](zh-reversed-answer.eqg) |

**All four answers missed the requested sequence.** In English, the writer followed the exchange but put the cities in reverse order each time. In Chinese it omitted Wuhan. The controls in this example change only the positions of the two images within each language. The model sees the two original rectangles where the numbered handles appear in the editor.

[![The first English request and its reversed reply](en-notes.png)](en-notes.png)

Run the model once and save the question, answer and intermediate decisions in a fresh directory.

```bash
python -m equisymbol.reading --device 0 --replay \
  --glyphs evidence/stream-v1/mixed-reading/examples/en-notes-input.eqg \
  --out train-result

python -m equisymbol.reading --device 0 --text 'What time does the train leave?' \
  --out typed-result
```

A command may mix `--text`, `--image`, `--tokens` and `--glyphs` in order. A photograph supplied on its own passes through the page detector. **Insert picture** keeps a rectangle intact inside a sentence. The reader recovers spelling from the visible cells where it can and reports any fallback to a common picture in `reply.json`. In Python, `Reader.ingest` makes a stream, `Reader.compose` joins pieces, and `Reader.ask` returns a turn whose `glyphs` can be read again. Use `Reader.read_stream` for the accompanying position counts.

## What the browser check establishes

The Chromium run restored all twelve everyday answers and all eleven book replies, including every saved decision and output stream. It reproduced one previous model output from each of 17 illustrated subjects. The four cases above matched direct Python generation. Both original orders reproduced their complete replies from the downloaded questions. The [narrow view](mobile.png) also fit the available width. These checks concern transport and model agreement. The [487-question comparison](../README.md) measures accuracy separately.

The first comparison stopped while reading a field called `status` from stored book records. Those records use `state`. The completed check compared every entry, proposed term, state, drawing count and completion flag, as well as all replies.
