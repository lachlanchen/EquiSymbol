# Where did this mark come from?

Open [the offline viewer](index.html) from a local checkout, or download the [standalone HTML](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/writing-application/index.html) and open the saved file in a browser. Choose a question and an answer policy, then move along the answer. A selected letter can point to a crop from the page, a crop from the question or a new drawing. The point is the writer's attribution for that step. Other copies of the same mark may contribute to the prediction.

![The inspector with an English question, its printed source and a response](desktop.png)

## Use a local document

On the research workstation the following commands each create a private directory. Use a new output path for every run. Both commands load the installed model weights and run real inference. Reading the example above needs only a browser.

```bash
tools/ilm-trace --page page.png --ask "Which experiment finished first?" --out ./trace-one
tools/ilm-trace --page page.eqg --read question.png --out ./trace-two
```

Open `trace-one/index.html` or `trace-two/index.html`. Both files contain the submitted material. Keep the entire folder private when reading personal documents. Each input can be a picture, a text file, a JSON array of native vocabulary IDs or an anonymous EQG glyph stream. Use `--passage` and `--ask` to give the strings directly. The experiment covers English passages up to 4,096 marks and questions up to 256. It requires local reader, camera and writer checkpoints and a CUDA device. The public example archive contains no checkpoints.

## What the example verifies

For the first pictured question, “How many pictures did each reader see?”, the reader writes “two”. The inspector also shows wrong and incomplete responses where they occur. All twelve questions about six published studies were fixed in [the earlier application](../passage-application/). We supplied each question and source as text, IDs, anonymous glyphs, pictures and a second pass through the glyphs read from the pictures. Each input went through all four policies.

Root gave 12 complete exact answers per input condition, Restart 11, Continue 9 and Continue with forward motion disabled 2. The selected addresses, proposed outputs and stops agreed between text, ID and glyph inputs and between the pictures and their decoded streams. We checked all 240 calls against the returned images and glyph packets. A fresh command outside the checkout reproduced the first pictured result. The [browser check](browser.json) exercises 48 pictured answers and 200 selectable positions at both [phone](mobile.png) and [desktop](desktop.png) widths.

These examples test the interface and address tracking. They do not estimate accuracy on new stories. The [larger comparison](../continuing-ink/) retained Root and shows how seldom either trained writer could put several pieces of an answer together.

[Selection](protocol.md) · [Run](run.json) · [Recount](result.json) · [Calls](calls.jsonl.gz) · [Addresses](addresses.jsonl.gz) · [Reply packets](replies.zip) · [Code](../../../equisymbol/answer_trace.py)
