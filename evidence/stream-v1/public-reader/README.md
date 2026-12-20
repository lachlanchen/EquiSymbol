# Ask a question with the public reader

Type a sentence and press Send. The **page** is optional. The answer appears as marks, and the same marks can become the next question or the next page. To check that a number was understood, edit one digit in the source and ask again.

This edition pairs EquiSymbol's glyph interface and line camera with the original [Qwen3-VL-2B-Instruct snapshot](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). The language and vision backbone comes from Qwen. Its weights stay fixed. The separate [adapted writer](../visual-dialogue/) and [illustrated library](../reader-kit/) have additional local dependencies. Their scores and book answers do not describe this edition.

## Run locally

Use the repository root on Linux, Python 3.10 and a fresh virtual environment. The measured system has an RTX 4090 D. The [seven font faces](../../../equisymbol/visual_dialogue/ink.py) come from the Debian packages `fonts-noto-cjk`, `fonts-noto-core`, `fonts-hanazono` and `fonts-dejavu-core`. Use Pillow with RAQM for text shaping. Keep the checked-out camera and alphabet under `models/glyph-stream`.

```bash
python -m pip install -r requirements-reader.txt
python -m equisymbol.setup_reader --download
python -m equisymbol.setup_reader --check
python -m equisymbol.reading --model public --device 0 --replay
```

Open [the reader on this computer](http://127.0.0.1:8193/). For CPU inference use `--device cpu` and omit `--replay`. For a remote workstation, forward its loopback port 8193 to your computer. Stop the reader with Ctrl+C.

If the snapshot is already on disk, use `python -m equisymbol.setup_reader --folder /path/to/snapshot` in place of the download command. The installer checks [eleven files](../../multimodal/assets.json) totalling 4,266,647,442 bytes, then links them into `.local/multimodal/base`. Keep their originals in place. With an existing installation start with `--check`. The reader itself works offline.

## Read the answer again

Use a new output directory for each command. To ask about the **visible answer** supply its EQG file as a page. To use a saved stream as the **question**, use `--glyphs FILE.eqg`.

```bash
python -m equisymbol.reading --model public --device 0 --replay \
  --text 'Translate into Chinese: The last train leaves at seven.' --out train
python -m equisymbol.reading --model public --device 0 --replay \
  --text 'When does the last train leave?' --page train/answer.eqg --out time
```

Open `answer.png` to see the result. Keep `answer.eqg` for further use. Inspect `reply.json` for the route, model decisions and stopping reason. You can also interleave `--text`, `--image`, `--glyphs` and `--tokens` in the order in which they should be read. The [stream interface](../visual-input/) describes the token and page formats.

```python
from pathlib import Path
from equisymbol.reading import open_reader

with open_reader(model="public", device="0", replay=True) as reader:
    question = reader.ingest("What time does the train leave?")
    page = reader.ingest(Path("timetable.png").read_bytes())
    answer = reader.ask(question, page=page)
    Path("answer.eqg").write_bytes(answer.glyphs.payload)
```

## What enters the model

Typed text and token files produce glyphs. When the glyphs have a verified spelling the reader can reuse the corresponding token embeddings. Use `--sight` to send the whole question through vision. A photograph retains the original page, positions and editable regions. The camera also proposes a spelling. The picture remains available when that spelling is wrong. The [output layer](../../../equisymbol/visual_dialogue/surface.py) selects a path of glyphs from tied model scores and reads it back for the next decision. A picture with no Unicode name can survive as input. This edition cannot freely draw every new symbol it sees.

The [isolated installation](installation.json) used checked-in code and assets with a local copy of the snapshot. It found 151,645 glyph paths and 4,044,182 optical parameters. The [camera check](camera.json) recovered every original RGB pixel in 80 of 80 views, including rotations and skew. Pixel preservation alone says nothing about whether a character was identified or a question was answered correctly. See the [test design](protocol.md).

## A complete conversation

[![Read the previous answer as a new page](examples/again.png)](examples/)

No image is needed to start. In the [isolated browser run](result.json), a typed English sentence, its saved EQG and its token file produced the same visible Chinese answer and the same intermediate marks as the CLI. We passed that answer back as a page. A question about the time elicited **7:00**.

[All 13 unedited displays and glyph streams](examples/) include photographed questions, two different train notes, the saved first page reopened and two pictures inside a single question. Every answer stopped. The original Qwen model read the two destinations in the right order here. The [receipt continuation](../linked-pages/examples/) on the same backbone reversed them. These are known examples, so the check establishes operation and reproducibility only.

The public reader used 2,127,532,032 backbone and 4,044,182 optical parameters. One complete CLI invocation took 10.74 seconds. In a separate process, loading took 6.30 seconds, the browser session took 23.98 seconds and peak GPU allocation was 4.03 GiB. The [original environment](installation.json) included a shared local snapshot, public model assets and checked-in source files. The camera and rendering fonts ran on the host.
