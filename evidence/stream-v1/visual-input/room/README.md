# Type a question or show it to the reader

[Typed question](predict/typed.png) · [Pictured question](predict/camera.png) · [Change a page](predict/travel-b.png) · [A failed explanation](predict/origin.png) · [Chinese interface](predict/mobile.png)

[![A typed English request and the resulting Chinese glyph stream](predict/typed.png)](predict/typed.eqg)

Type a sentence and press **Send**. A page is optional. **Open question** takes a picture or saved glyphs. **Add page** supplies a separate reference. To send words through the image encoder, select **Read typed words as a picture**. Save either side of the conversation as an EQG file, then open that file to ask from the same marks. **Use as page** lets you ask about the last reply.

## Try it locally

The [reader](../../../../equisymbol/reading_room.py) runs on the computer holding the [backbone](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203), detector, fonts and glyph tables. Run one of these commands from that installation. Use an idle graphics card or change `--device 0` to `--device cpu`. The first command uses the original weights. The second requires the [trained visual update](../../visual-dialogue/predict.json) on the same computer. The repository contains measurements of that update. The weights stay local.

```sh
python -m equisymbol.reading_room --device 0
python -m equisymbol.reading_room --device 0 --model predict
```

Open [English](http://127.0.0.1:8193/) or [中文](http://127.0.0.1:8193/?lang=zh) on that computer while the process runs. The server listens on loopback. The GPU process holds the training lock until exit.

A command-line request needs a new output directory. The second example reuses the first answer as the page.

```sh
python -m equisymbol.read --device 0 --text "Translate into Chinese: The last train leaves at seven." --out first
python -m equisymbol.read --device 0 --page-glyphs first/answer.eqg --text "What time is mentioned on the page? Answer in English." --out second
python -m equisymbol.read --device 0 --image evidence/stream-v1/visual-input/room/predict/math.png --out arithmetic
```

The [command](../../../../equisymbol/read.py) also accepts `--glyphs`, `--stream` and `--tokens`. A token file is a JSON object containing `vocabulary` (either `native` or `qwen`) and the corresponding integer list `ids`. The same formats work for an optional page with the `--page-` prefix. Use `--sight` to read the question visually even when every glyph has a known spelling.

## What the model saw

The [input layer](../../../../equisymbol/visual_dialogue/reading.py) removes text labels. For a flat sequence, exact pixel matches can recover a spelling. The tokenizer must also preserve that spelling exactly. Otherwise the model reads the picture. A page keeps rectangles, coordinates and the surrounding paper. A rectangle can contain several characters. The reader can therefore keep a shape without knowing its name. The visual backbone still processes a reconstructed image. Region detection alone does not save its computation.

The first marks are available before feedback to the writer. The final stream and the raw decisions are separate downloads. The language backbone still uses token embeddings internally. A glyph rendering can be perfectly legible and the answer wrong.

## Twelve browser requests on each writer

[Conditions set before the run](../room.md) · [Original](untouched.json) · [Updated](predict.json) · [Browser replay](../../../../research/visual_input/room.py)

Both writers answered the [Chinese arithmetic picture](predict/math.png) with 3. That picture was rendered with a second typeface and simulated damage. The [notebook follow-up](predict/follow.png) asked who took the other notebook. Both writers identified Noah. Neither task supplied a reference page.

| Input | Original | Updated |
|---|---|---|
| Typed train sentence | 最后一班火车七点发车。 | 最后一班火车七点发车。 |
| Saved [question glyphs](predict/question.eqg) | Same | Same |
| [Sentence as a picture](predict/typeset.png) | 最后一班火车七点发车。 | 最后一班火车七点出发。 |
| [Previous answer as a page](predict/answer-as-source.png) | 7:00 | 7:00 |
| [First note, edited note](predict/travel-b.png), [first note restored](predict/restored.png) | 武汉, 苏州, 武汉 | 武汉, 苏州, 武汉 |
| Stopped before the 192-step limit | 10/12 | 11/12 |

Both accounts of the history of 水 ran out of space. The [first](untouched/origin.png) described modern 水 as two strokes. The [second](predict/origin.png) attributed the form to a person with a water droplet. Neither supplied dated evidence or original forms. For comparison, the [illustrated reader](../../visual-anchor/) can return original drawings from an indexed reference. The original writer also reached the limit on the question about ZLVQ.

The updated model used 2,127,532,032 backbone parameters, 6,225,920 trained update parameters and 16,205 detector parameters. Peak allocated GPU memory was 4,388,099,584 bytes on a single RTX 4090 D. The twelve actions with browser startup and model restoration took 20.23 s, versus 26.94 s on the original. The original also wrote more before stopping. These are individual runs of deliberately chosen examples. They cannot establish a speed or accuracy advantage.
