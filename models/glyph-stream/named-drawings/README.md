# Quoting historical forms in the order named

This reader finds the order of the requested names on a pictured question. It returns the drawings from the corresponding labelled rows of one atlas entry. An illustration can retain its original strokes without having a Unicode code point.

## Run a quotation on the CPU

With the [project dependencies](../../../docs/language.md#start-on-one-gpu) installed, start in the repository root with a fresh output path.

```bash
python -m equisymbol.named_forms --heading 馬 \
  --question '请依次展示“馬”的甲骨文和金文原图，再用中文简短说明区别。' --out horse
```

Inspect `horse/reference.png`, `horse/answer.eqg`, `horse/answer.png` and `horse/reply.json`. The supplied heading skips character identification. This example selects the third and second rows in that order, oracle bone and bronze. The quotation mode returns just the pictures. To request an explanation, open the returned stream as the next source in the reader.

Omit `--heading` to ask the shared Qwen3-VL-8B-Instruct backbone to select a heading by reading the question image. The same command accepts a photograph of the question via `--image`, an EQG via `--glyphs` or token IDs via `--ids`. Use one input at a time. A missing heading, an uncertain or empty list, or a missing or ambiguous label can produce an abstention. The JSON records the reason.

## The two decisions

1. A convolutional reader deskews the print and lays out at most twelve lines on one 32 × 1,664 strip. Five residual blocks combine information across horizontal positions. A fixed regular simplex represents six caption identities and the blank. Each of the 157 distinct lists of at most three names, including the empty list, collects all its [alignment paths](../../../evidence/stream-v1/named-drawings/theory.md). A list must have more than half the original probability to be accepted. The threshold measures agreement of paths within the model. A wrong reading can pass.
2. The reader compares each predicted identity to the physical captions on the selected plate. Cropping corresponding cells yields the answer stream. The public atlas provides oracle bone, bronze and seal categories with varying coverage by heading. It uses fixed caption typography and row geometry. A photograph of a different reference book with other labels requires its own page reader.

The 247,139 trainable parameters concern the order of mention. The complete language model is much larger. The simplex has the same number of output coordinates as a seven-class softmax. This experiment cannot attribute the effect to a reduction in parameters or establish a benefit of the simplex over ordinary logits.

## Fit and checks

We rendered 24,576 distinct English and Chinese requests using 1,574 training headings. Eight epochs of 96 examples per batch gave 2,048 updates. The final fit took 32.9 seconds on one RTX 4090 D, with 2.02 GiB peak allocated memory. This excludes data preparation and the shared heading model. The [fit record](../../../evidence/stream-v1/named-drawings/fit.json) binds both files here. `reader.json` fixes the order of caption identities and the SHA-256 of `reader.safetensors`.

[Evaluation plan](../../../evidence/stream-v1/named-drawings/protocol.md) · [Source](../../../equisymbol/visual_dialogue/named_drawings.py) · [Lean argument](../../../research/formal/NamedDrawings.lean) · [Training](../../../research/named_drawings/train.py) · [Isolated package check](../../../evidence/stream-v1/named-drawings/installation.json)
