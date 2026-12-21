# Inspect the answer beside the photograph

[Evaluation](README.md) · [How the field is computed](method.md) · [Other public questions](examples.md) · [CLI](../../../equisymbol/answer_with_region.py)

Use this reader when you want an answer and a place in the image to check. The model can be wrong about either. A region marks what a separate spatial predictor expects a reviewer to select. It does not trace every computation that produced the words. Retain the full image for inspection.

Follow the [reading desk installation](../reading-desk/usage.md) for the 8B weights and the region files. Run the commands from its repository root. For the browser shown in the [examples](README.md), run `python -m equisymbol.inspect_answer --device 0` and open the local address it prints. With a photograph open, enter your question and select **Show area**. **Read this area** makes only the selected pixels available as a new source. **Compare answers** asks three readers in two ways when the question can be read back as text. The reader uses the experimental Ink weights. It runs locally. A fresh output directory receives the source page, question, complete answer and visual evidence. Keep that directory private for personal photos.

```sh
python -m equisymbol.answer_with_region \
  --page evidence/stream-v1/answer-region/coffee.png \
  --text 'What utensil is next to the cup?' \
  --out /tmp/cup-first
```

Open `answer.png` to read the answer and `mask.png` to see the prediction in the original coordinates. When the mask is nonempty, `region.png` contains the selected source pixels at their original resolution. Outside the selection, all four colour and alpha bytes are zero. The bounding rectangle in `reply.json` has an exclusive right and bottom edge. Use `region.eqg` as the next input without identifying or transcribing the mark. For large crops each packet in `region/` carries a horizontal strip with an address in `reply.json`.

```sh
python -m equisymbol.answer_with_region \
  --page /tmp/cup-first/region.eqg \
  --text 'What do you see?' --out /tmp/cup-next
```

The second question is independent. It has access only to what you passed back. `answer.eqg` is the visible answer and `decisions.eqg` retains individual marks before fragments are rejoined. The request is printed by default, including the short-answer instruction when the input has an exact spelling. To use a picture of the question, use `--image question.png`. You can also use `--tokens pieces.json` or `--glyphs question.eqg`. With `--typed` the request itself must round-trip through the alphabet exactly. With `--verbatim` the reader adds no instruction.

```sh
python -m equisymbol.answer_with_region \
  --page evidence/stream-v1/answer-region/coffee.png \
  --glyphs /tmp/cup-first/question/glyphs.eqg --verbatim \
  --out /tmp/cup-replay
```

[Coffee photograph](coffee.png) by Rachel Michetti, [CC0 via scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee). Spatial coefficients trained on the [VizWiz-VQA-Grounding](https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/) training split by Chen and colleagues, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The public page uses the released model's own predictions.
