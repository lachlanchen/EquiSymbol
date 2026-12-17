# Ask the same page a second question

[Reading comparison](README.md) · [Browser record](browser/browser.json) · [Interface check](transport.json) · [Python API](../../../equisymbol/visual_workspace.py) · [Browser test](../../../research/check_reading_room.py)

The same printed sentence answers two questions. Asked who wore a coat, the model returned the picture of **The baker**. Asked which colour it was, the model selected **red**. The earlier [Local reader](../page-session/browser/coat.png) had selected the person for the colour question. These are two observations on a familiar example. The [article study](README.md) estimates transfer.

[![A CPU reading of the printed coat sentence showing the original, individual marks, the question and the selected name](browser/coat.png)](browser/coat.png)

The camera found 26 positions. Each has two views. **Original** contains the unaltered source cut. **Working** is what the model reads. Orange identifies the selected positions. Choosing a mark opens a comparison between its two views. You can replace a working mark with a picture and ask again without reopening the source.

[![The original T and a replacement pictured sign are side by side. The reply to the colour question is red.](browser/anonymous.png)](browser/anonymous.png)

After the first letter was replaced, the colour answer still contained the same three marks. The selection mass changed. In the separate command-line check, asking who wore the coat still returned all nine marks of the subject, including the replacement, with **no forced digital spelling**. Restoring the original letter restored the first selection. The test also took a free reply back in as a new page. Selecting visible evidence and composing new text are different tasks.

## Try a page

Use the [browser](../../../equisymbol/lightbox.py) on a computer with an exported model. This repository carries code and hashes. The trained state, source archives and raw evaluation pages stay in the training installation. From the training checkout, export `MODEL` to the manifest from the Bound export and `PIN` to the corresponding externally recorded SHA-256. In this experiment `PIN` was `93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc`.

~~~sh
python -m equisymbol.lightbox --manifest "$MODEL" --sha256 "$PIN" --port 8187
~~~

Open the printed local address on the same computer. The examples are [a notebook](browser/letter.png), [a Chinese postcard](browser/river.png) and [a coat](browser/coat.png). Append `?sample=empty` to start with a blank page. The reader holds one page in memory. Opening a page replaces the previous one across tabs. Choose **Clear page** before leaving a shared session. The model is experimental. Inspect the visible source, especially when the question admits several plausible names or places.

* **Open a page** accepts an upright picture, typed passage, native token IDs, a Walsh packet or numbered PNG frames. You can also paste a picture. Rendering type as an image sends the PNG through the camera. The phrase reader accepts a page and question totalling at most 960 measured positions.
* **Point** selects part of the page. **Write** uses a separate drawing head inside the same model. It can produce missing marks or answers unrelated to the source. The phrase model has no masked drawing head.
* To reuse exact pictures, choose **Save frames** and open the frames together in order. A saved Walsh packet preserves token IDs for a complete spelling. It cannot encode arbitrary changes in the appearance of each mark.
* Click a position to change it. The location belongs to the original image even after replacement. The [narrow-screen view](browser/mobile.png) uses the same controls.

## A local call

~~~python
from pathlib import Path
import os

from equisymbol.visual_workspace import open_model, encoded

desk = open_model(os.environ["MODEL"], os.environ["PIN"])
path = Path("evidence/stream-v1/one-model/examples/print.png")
page = desk.submit({"op": "open", "source": {"image": encoded(path.read_bytes())}})
for question in ["Who wore a coat?", "What color was the coat?"]:
    result = desk.submit({"op": "read", "revision": page["revision"],
                          "question": {"text": question}})
    row = result["reply"]
    print(row["status"], row.get("spelling", {}).get("text"))
    if "answer" in row:
        frames = [result["files"][k]["data"] for k in row["answer"]["frames"]]
desk.submit({"op": "close", "revision": page["revision"]})
~~~

## Reopening the marks on a CPU

A [separate check](../../../research/glyph_transport.py) restores the same reader on one CPU core and runs fourteen public operations. It decodes 58 saved streams and 11 packets. In English and Chinese the same question and paragraph entered as text, native token IDs, a Walsh signal or image frames. All four routes returned the same marks. Omitting the spelling kept the selection intact. A [printed example](../one-model/examples/print.png) came through the line camera with no rectangles supplied. Replacing the first mark in the working stream by a [new picture](../one-model/examples/mark.png) left the observed pixels and their coordinates intact. Undoing it restored both answers.

The following [actual responses](transport.json) are interface examples, excluded from all performance estimates. The first question asks who has a red coat. The second asks where the trees are. The printed questions ask who wore the coat and its colour. The free writer has up to 32 output positions. A successful replay can preserve a wrong answer exactly.

| Source | Zero-based selection | Spelling | Stop |
| --- | --- | --- | --- |
| en | [0, 9) | <code>The baker</code> | interval |
| en-free | – | – | limit |
| zh | [8, 12) | <code>水池旁边</code> | interval |
| zh-free | – | – | eos |
| picture 1 | [0, 9) | <code>The baker</code> | interval |
| picture 2 | [17, 20) | <code>red</code> | interval |
| mark 1 | [0, 9) | – | interval |
| mark 2 | [17, 20) | <code>red</code> | interval |

“树在哪里？” asks where the trees are. The passage puts the trees in the courtyard and the grass beside the pool. The model selected 水池旁边, the wrong location. The dash in the spelling column marks unavailable text, including an unnamed shape. The free English reply hit its limit. All stops, positions and visual fingerprints are in the [check record](transport.json).
