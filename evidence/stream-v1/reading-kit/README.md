# Read a page offline

The [phrase reader](../visual-phrases/) can run from one folder without the training checkout. It opens an image once, keeps the positions of its marks, and answers questions by selecting and spelling a span. The optional spelling can fail even when the visual answer survives. Inspect the changeable field and the original page side by side in the [reading room](../visual-phrases/reading-room.md).

## Run a local installation

Set `R` to the folder containing `inventory.json`. The current weights are local research assets. This repository contains the exporter, verification code and [measurement](result.json). Cloning it alone does not install those weights.

```bash
python "$R" check c6d36b809364d393a5400327d0f0727cb1034bcc94853bf7aea4181a37410791
python "$R" serve
```

Open the printed loopback URL on the same computer. The server holds one page at a time. To obtain the evidence, visual answers and their corresponding EquiSymbol packets as files, use a new directory outside the installation.

```bash
python "$R" read --source-image "$R/examples/print.png" \
  --question "Who wore a coat?" --question "What color was the coat?" \
  --codes --output answers
python "$R" read --source '院子里有两棵树，水池旁边是草地。' \
  --question '树在哪里？' --output trees
python "$R" read --help
```

[The printed example](../one-model/examples/print.png) yielded “The baker” and “red” from the intervals [0,9) and [17,20) in 26 detected marks. The `result.json` file links the locations, original and working glyph frames, rendered answers and spelling records. Use `--pictures-only` to omit spelling. For a change to the first working mark add `--edit "0=@$R/examples/mark.png"`. The stored source pixels survive the edit. Use `--source-frames` with the working frame paths in a JSON list to read a stream directly. Frame input preserves glyphs but carries no page coordinates. The CLI also accepts native IDs and Walsh packets for the passage and question. This is a passage reader. A fluent explanation, historical identification or answer absent from the page requires a different capability. The experimental `write` action can produce incoherent text.

## Export an existing trained model

From the training checkout with the original fitted state, use a new output folder. Export uses hard links to the verified large data files by default. Treat those files as immutable. Use `--copy` for a separate installation on a different disk, keeping hidden directories and the included font licences. Review the training materials' terms before redistributing weights.

```bash
R="$PWD/.local/stream-v1/reading-kit/release"
python -m research.reading_kit.export \
  --manifest .local/stream-v1/visual-phrases/bound/model.json \
  --sha256 93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc \
  --out "$R"
python -m research.reading_kit.replay "$R" \
  c6d36b809364d393a5400327d0f0727cb1034bcc94853bf7aea4181a37410791 \
  /tmp/kit-check.json
```

The inventory digest applies to this edition of the code and the weights together. A different export needs the corresponding independently recorded digest. Verification compares ordinary files and rejects unexpected members and links. It allows the interpreter's automatic cache of the directory entry point. Use only a trusted installation.

## What was checked

[Two exports](../../../research/reading_kit/) yielded the same inventory. It covers 280 files totalling 108,298,470 bytes with the index. Model files occupy 89,196,544 bytes and alphabet assets another 17,397,480. These counts exclude Python, libraries, the compiler and temporary memory. The stage uses a local C++17 compiler. The test used Linux, GCC 13.3, Python 3.10.13, PyTorch 2.11.0, torchvision 0.26.0, NumPy 2.2.6, OpenCV 4.11.0, Pillow 10.4.0, safetensors 0.4.3 and tokenizers 0.22.2.

An empty working directory, a cleared Python path and a hidden GPU separated the run from the original service. A fresh CLI process reproduced all 14 output files. A second process loaded 168 application modules from the installation and ran the [14 earlier input checks](../visual-phrases/transport.json) without their expected records. The comparison reproduced all 58 original streams, 11 decoded packets and three cases with incomplete spelling. Two requests through a temporary local HTTP service reproduced four more streams of evidence and answers. The checks include Chinese and English, unknown ink, a visual edit and free writing. The scripts compare file content, spelling and geometry without comparing timestamps. The examples test consistency. For accuracy use the separate article comparison.

The CLI took 10.49 seconds from process start through exit for both questions on one CPU core. The second process peaked at 1,029,212 KiB. These observations include imports and temporary compilation on a shared workstation. They do not measure the [warm single-GPU comparison](../visual-phrases/focused-result.md).
