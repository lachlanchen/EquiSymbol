# Divide a picture into marks without identifying its words

```bash
python -m equisymbol.white_cuts question.png --out input-marks --quote reply
```

Use two new directories, or omit `--quote reply` to prepare just the image. The question can come from a photograph. The second option runs the [experimental illustrated reader](../point-and-read/). To use a packet elsewhere, call `equisymbol.language.Source.open("input-marks")`. The reader can consume that object directly. The same operation is available as `equisymbol.white_cuts.photograph(image_bytes)`.

We find gaps along rows and then columns. Dark ink suggests where to cut, but only a completely white sample can be omitted. Grey, off-white and coloured marks survive even when the segmentation misses them. The contract is byte equality on the oriented RGB page after transparency has been composed onto white. File metadata, JPEG coefficients and hidden colours under transparency are outside the contract.

## Does the answer change?

All 1,536 printed questions yielded identical input pixels, optical decisions, returned pictures, glyph bytes and stops. These include 746 complete responses and 790 abstentions. The same incorrect readings remain. Across the first 24 headings, 384 paired requests took 62.01 s through the word detector and 23.27 s through the cuts. This is a **2.66-fold speedup** (95% paired interval 2.59–2.73). Median latency was 143.4 and 56.5 ms. Every heading took less total time.

The model was already in memory. We timed a single CPU core from input bytes to the in-memory response and packet, with a separate warm-up and alternate order. The total size of the 1,536 input streams fell from 65,461,048 to 47,297,120 bytes. The [Lean calculation](../../../research/formal/WhiteCuts.lean) optimizes a one-dimensional proxy given the gaps and address budget. It places no lower bound on savings in the actual files.

The fast path suits readers that look at the complete restored picture. Use the word detector when an edit or a question refers to individual words. A projected mark can contain several words or only part of a character.

[Plan](protocol.md) · [Proof checks](proof.json) · [Timing and byte totals](result.json) · [Paired execution](../../../research/white_cuts/requests.py) · [Tests](../../../tests/test_white_cuts.py)
