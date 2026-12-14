# Answer with the original glyphs

This CPU reader chooses up to 96 neighboring glyphs from a passage. Give the question and passage together up to 960 glyphs. It always returns a span. It cannot tell when the passage contains no answer. [Read the evaluation and limitations](../../../../evidence/stream-v1/visual-selection/attention/transfer/).

## Two images, no text input

From the repository root with the project environment installed, try the [English question](../../../../evidence/stream-v1/visual-selection/attention/transfer/examples/solar-question-000.png) and its [passage](../../../../evidence/stream-v1/visual-selection/attention/transfer/examples/solar-source-000.png).

```bash
d=evidence/stream-v1/visual-selection/attention/transfer/examples
python -m radial.quote_ink --source-frames "$d/solar-source-000.png" \
  --question-frames "$d/solar-question-000.png" --output reply
```

Open `reply/answer.html` for an image-only answer. Use `reply/answer-000.png` in the next question to keep all pixels. The display thumbnail `answer.png` has a different scale. The [selector](selector.safetensors) uses the shared [camera](../cuts/eye.safetensors). These two weight files and the [fit record](../../../../evidence/stream-v1/visual-selection/attention/transfer/fit-partner.json) suffice for the framed input path. The training attention maps are absent at inference.

## Type, photograph or reuse an answer

The local installation can also draw a typed passage, find and order characters in a scan, or load an existing glyph stream. The printed page path needs the additional document detector and layout models. Cropping or ordering errors can change the result.

```bash
python -m radial.quote_ink --text '长江发源于青藏高原，流入东海。' \
  --question '长江流入哪里？' --output river
python -m radial.quote_ink --scan page.png --question-scan question.png --output marks
```

Use `--stream` and `--question-stream` with a saved HTML sheet or .eqg file. The selector discards names before inference. `answer.json` reports the positions on the original page. `answer.edge` points back to the matching image cells. Keep the source with that address.
