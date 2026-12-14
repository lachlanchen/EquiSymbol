# An answer can carry a drawing with no name

The [visual question reader](../) selects one continuous part of a supplied page. The reply contains the original colour pixels and their location. Nothing requires the selected shape to have a known name. The code carrying the two edges is distinct from the optional code carrying the pictures.

## What came back

The following are the two public questions fixed in the [check](protocol.md). They illustrate what one run returned. They are separate from the article tests.

**What passes between Earth and the Sun?**

[![Framed input sentence about a solar eclipse](solar/source0.png)](solar/source0.png)

[![The eight original cells for the Moon](solar/answer-000.png)](solar/answer.html)

The model selected cells 28 through 35, counting from zero. The [location and scores](solar/selection.json) refer to the page above.

**长江流入哪里？**

[![The complete answer selected by the reader](river/answer-000.png)](river/answer.html)

It returned all 15 cells of the [input](river/source0.png). The sentence contains the requested location, 东海. The requested short answer is only two cells. The [winning interval](river/selection.json) had a score above 0.999. The score measures preference over allowed intervals, without an option to abstain.

## Use the model

Run from the project root with the local weights installed. Both input options accept text, framed PNGs, ordinary images, individual marks and earlier answers. Parts keep their order. Use a fresh destination.

```bash
python -m radial.quote_visual_page \
  --release ad908bb63f0d7a9870217044a6e93b6ac8d5e6a404201192b33c6424e468c2dc \
  --source-frame evidence/stream-v1/page-encoder/questions/interface/solar/source0.png \
  --question 'What passes between Earth and the Sun?' \
  --output /tmp/visual-quotation
```

Open `answer.html` locally. You can use it as a later `--source-stream`. The file `answer-000.png` is a lossless frame. `answer.edge` protects the coordinates. Add `--packet` to export the pictures in an EquiSymbol packet. The maximum is 960 cells for the passage and question together, and 96 cells for the answer. The model works on pictures after segmentation. It cannot guarantee correct cuts in a photograph.

## Independent replay

For two questions on each of the first eight mixed-type articles per language, CPU inference reproduced all 32 earlier GPU selections, including the pictures. Removing or falsifying all spelling and coordinate fields had no effect. We then replaced the first cell of **each model answer in its source passage** with a newly constructed translucent 23 × 19 mark and asked again. The test concerns transport, including cases in which the model had chosen the wrong answer.

| Consequence | English | Chinese |
|---|---:|---:|
| Replaced marks | 16 | 16 |
| Included in the new answer | 16 | 15 |
| Entire interval unchanged | 16 | 11 |

All included marks retained their colour and alpha bytes in the picture, standalone page and packet. One Chinese selection moved off the mark. Neither identical intervals nor faithful copying establish comprehension of the new shape. The result qualifies this reader as an **optional** model. It does not replace the general language or optical readers.

On one CPU core the median warm selection took 666 ms. The reader weights occupy 158,641,600 bytes and the eye a further 3,654,024. Separate layout and packet costs apply when used. The [replay](replay.json) includes timing for six fresh processes, four on evaluation cases and two on the public examples, plus the signed image and coordinate records. The private article images stay with the corpus.

[File interface](../../../../../radial/quote_visual_page.py) · [Replay program](../../../../../research/replay_stream_quote_interface.py)
