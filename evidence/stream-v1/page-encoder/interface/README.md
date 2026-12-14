# A page can come back as another question

[Try a mixed sheet](http://127.0.0.1:8180/canvas?demo=mixed) · [English example](http://127.0.0.1:8180/canvas?demo=english&lang=en) · [Chinese example](http://127.0.0.1:8180/canvas?demo=history) · [Verse](http://127.0.0.1:8180/canvas?demo=verse)

The links use a running local workspace. The page keeps the source, the returned picture and any proposed spelling separate. You can send the new drawing back as input, change a stroke, or keep it as a picture without ever asking for a name.

[![The original English screen with the 16 by 16 stamp and the independently offered letter](../canvas/english.png)](../canvas/english.png)

## What crossed the boundary

1. Open a photograph, a framed picture, an HTML glyph sheet or a packet. Or enter text, marking gaps with □. In the browser the model accepts up to 768 cells. A selected gap asks for one printed unit. A shaped unit can include several characters.
2. The painter receives the visible cells and the selected gap addresses. It cannot inspect a mark under a gap. The green outlines show the positions of the returned images. With no gaps the redraw action predicts new stamps for the entire page. This can change unfamiliar ink.
3. **Use as input** sends the pictures back. The image sheet preserves their dimensions, positions, colour and transparency. A matching packet offers another way of carrying the same images. Neither requires an ordinary character for every cell.
4. **Read PNG** sends only the new grayscale stamp sheet and a score cutoff to the interpreter. It can propose a spelling or leave a cell as ink. Its own packet can therefore differ from the visual export. The [paragraph check](../restoration/) counts errors at the initial 80% setting.

## All three typed examples

The [design](protocol.md) fixed the examples in advance. These familiar passages are illustrations and may occur in training. The table shows the most probable character at every gap, including guesses the interface declined. The original predictions remain linked.

| Input and exact returned picture | Reference | Unfiltered reading | At 80% |
|---|---|---|---|
| [甲骨文、金文、小□、隶书、楷书。](history/input.png) · [result](history/output.png) · [stamp](history/ink.png) | 篆 | 书 | picture |
| [春眠不觉□，处处闻啼鸟。夜来风雨声，花落知多□。](verse/input.png) · [result](verse/output.png) · [stamps](verse/ink.png) | 晓少 | 丳丳 | two pictures |
| [The sun rises in the east and sets in the w□st.](english/input.png) · [result](english/output.png) · [stamp](english/ink.png) | e | e | e at 80.4% |

The middle row is from Meng Haoran’s *Spring Dawn*. Painting over the first returned stamp with white changed the reader’s first choice to a space. The second choice and its score remained exactly the same. The [Chinese screen](../canvas/ink.png) shows how a blurred answer can survive in the visible intermediate layer despite an unsuccessful reading. The [mixed sheet](../canvas/mixed.png) includes pictured marks that can travel without a spelling.

## Working from files

From a checkout containing the measured weights, use new destination directories for each command.

```bash
python -m radial.fill_glyphs --text 'The sun rises in the east and sets in the w□st.' --marker □ --pictures-only --output /tmp/letter
python -m radial.fill_glyphs --read-sheet /tmp/letter/ink.png --threshold 0.8 --output /tmp/names
python -m radial.fill_glyphs --stream /tmp/letter/answer.html --holes 43 --output /tmp/reuse
```

The file interface uses zero-based addresses and accepts up to 4,096 cells. The last command conceals the same position again. A real photograph can enter with `--scan page.png`. Add `--illustrated` to test embedded drawings. Use `--composed` with text to retain contextual letter forms where the installed fonts permit. The optional naming route can open an alphabet for encoding. The painter works on anonymous pictures in either case.

## Verification

The [12 isolated processes](cli.json) matched the CPU library, including the automatic camera call on 151 cells. A translucent 23 × 19 mark passed through a framed image, a script-free sheet and an encoded packet without a changed pixel. The [browser replay](../canvas/browser.json) exercised 30 requests, including an edit, undo, import, packet export and reopening a page. The history example had identical PNG bytes in both tests.

On one CPU core the three typed processes took 2.19 to 2.87 seconds from launch. Median warm painting and reading combined took 74.1, 110.7 and 100.3 milliseconds in table order, excluding input conversion, packaging and network time. The file for the painter, encoder and optional name reader was 155,139,228 bytes, with a further 3,654,024 bytes for the optical model. A camera, a spelling table and the runtime libraries add their own costs. The CPU checks shared a host with a separate GPU training process.

[Painter and name reader](../../../../radial/stream_page_fill.py) · [File interface](../../../../radial/fill_glyphs.py) · [Browser interface](../../../../radial/stream_canvas_desk.py) · [Command checks](../../../../research/replay_stream_fill_command.py)
