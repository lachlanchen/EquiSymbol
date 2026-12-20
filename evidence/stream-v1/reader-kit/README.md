# Run the visual reader outside the training tree

[Contents and limits](protocol.md) · [Measured installation](deployment.json) · [Installer](../../../research/reader_kit/install.py) · [Command](../../../research/reader_kit/start.py)

The local installer checks the selected model and builds a self-contained directory of project files. It needs an existing installation of the measured weights, fonts, Python environment and, for illustrated answers, the licensed books. The private books and checkpoints stay on the host. Files on the same filesystem can share storage. No training examples or cached responses are required for inference.

## Install and verify

Run from the working tree with those materials in place. Give the installer an unused destination. It writes an inventory of required files and prints a digest. Keep the digest separately.

```bash
python -m research.reader_kit.install --out /path/to/new/reader \
  --reader b3288d846106ab929db6b1b770809a8fcc498d88fb98c659023d676244e929dd \
  --books --choice e014663f711cb4891dfd33f274fb2800cb2c5b5caeaa293904ec14c35aaf4102 \
  --history 3632487b9da83408c966b578903d34cffcd8066e2e96cce48a56ddc95f09171f
```

The book, choice and history options are optional. For the measured private installation the commands below use its saved digest. Substitute the digest printed at installation if your files differ. Use one GPU command at a time.

```bash
reader="$PWD/.local/stream-v1/reader-kit/release/box"
pin=0db3ba109645ae40512a41ce1b78100628d1c70d63444b0284bb4d2b762194be
python -B "$reader" --pin "$pin" check
python -B "$reader" --pin "$pin" answer --device 0 \
  --page-image "$reader/equisymbol/sight_ui/examples/train-page-0.png" \
  --question-image "$reader/equisymbol/sight_ui/examples/train-question-0.jpg" \
  --out first-reply
python -B "$reader" --pin "$pin" serve --device 0 --automatic
```

The server prints its local address. Stop it before other GPU work. The output directory of the command must be new. The optional chronological writer in this edition [failed the ordering test](../script-history/). A requested pair of stages and a complete timeline are different tasks.

## What ran

The installation comprised 336 files, 4,733,065,297 logical bytes, of which 4,255,140,312 were the shared Qwen3-VL-2B backbone. These sizes exclude Python, system libraries, fonts and the browser. Browser startup took 13.53 seconds. The three page questions took 2.36–2.63 seconds each on the running server. An additional question about 水 returned an oracle drawing, the Mandarin pronunciation in printed cells and a seal drawing. Both drawings matched their originals. It took 0.57 seconds.

The browser changed its destination from Wuhan to Suzhou on the changed page. Both earlier browser packets, the returned PNGs and visible glyphs reproduced exactly. All three page answers stopped, but none exactly matched the short reference because the model included explanations. On the first page the command and browser agreed on Wuhan and differed in the explanation. Their two glyph streams differ as well. The [command](../../../equisymbol/visual_dialogue/__main__.py) processes the page and question together. The [interactive path](../../../equisymbol/visual_dialogue/session.py) saves the page representation before processing the question. This observation alone does not isolate the cause. These are repeated integration examples with no new quality estimate.
