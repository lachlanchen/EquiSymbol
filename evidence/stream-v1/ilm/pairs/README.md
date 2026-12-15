# Ask for two things on one page

The first strip answers the question. The companion can show the record it came from. Both point into the same page. Either can be missing. A reader learns which field to return first from questions paired with ordered addresses. It receives no field selector at inference.

[Model](../../../../radial/ilm/relation.py) · [Training](../../../../radial/ilm/train_pairs.py) · [Inference](../../../../radial/ilm/read_pairs.py) · [Probability law](../binding/) · [Planned book task](../book/biography/pairs/method.md)

## A training file

Use UTF-8 JSON Lines, one page per line. The [format example](example.jsonl) has two invented pages. In the following record the first row occupies cells 0 through 12. The four digits start at 9 and the eight cells of the name start at 0.

```json
{"page":["Port Elm 1892","Lake Fen 1967"],"questions":[{"ask":"Which year for Port Elm?","first":{"interval":[9,4]},"second":{"interval":[0,8]}},{"ask":"Lake Fen的名称？","first":{"interval":[13,8]},"second":{"interval":[22,4]}},{"ask":"First year for Long Bay?","first":"absent","second":"absent"}]}
```

* A field can be a string, an image such as `{"image":"leaf.png"}`, a single mark `{"glyph":"mark.png"}`, a saved PNG frame, an HTML stream, a native token array such as `{"tokens":[70,455,1143,82]}`, or a list of these parts in order. See [field types](../../../../radial/ilm/records.py). File names are relative to the training file. The above example has two page parts. Each is a separate row. No separator is inserted.
* Give each answer as `{"interval":[start,length]}` using zero-based starts and a length of 1–32 cells within one row. A photo can instead use `{"box":[left,top,right,bottom]}` in the upright original image. The sensor first divides the image into rows and cuts. The [training projection](../../../../radial/ilm/regions.py) selects the closest interval by area overlap. It discards a weak location from supervision. It never recrops the page on these coordinates.
* Use `"absent"` to teach refusal. Use `null` for an unobserved answer. At least one output must be observed per question. If there are two fields, include paired prompts that reverse their order. Include absent cases that are difficult to distinguish from positives. Avoid using answers in the questions.
* A question can have up to 80 glyphs. The trainer keeps the measurements of a course in memory, up to one GiB. Work in separate courses for larger collections. Keep different views of one physical book leaf and different questions about one entry on the same side of the evaluation split.

## Train and restore

From the repository root with PyTorch and the [visual dependencies](../../../../requirements-ink.txt), run the following interface check.

```sh
python -m radial.ilm.train_pairs evidence/stream-v1/ilm/pairs/example.jsonl \
  --epochs 1 --output training
pin=$(sha256sum training/status.json | awk '{print $1}')
python -m radial.ilm.read_pairs --status training/status.json --sha256 "$pin" \
  --source 'Port Elm 1892' --source 'Lake Fen 1967' \
  --question 'Which year for Port Elm?' --output inspection
```

The two updates here only test the file formats. Our check received a refusal on both outputs. On actual data use a new directory, supply the course path, choose the full schedule and reserve unseen pages for testing. The default uses 12 epochs and group binding. Add `--independent` for the same model with separate decisions, or `--device cuda` for a GPU supporting bfloat16. Node 22 is required to process ordinary page photos.

Pause with `--until N` at an optimizer step. Repeat the command without that option and with `--resume DIGEST`, using the last reported status digest. The stored schedule, measured pixels, labels and training code have to match. To start on **new material**, supply `--weights training/reader.safetensors --sha256 WEIGHT_DIGEST` with a new output directory and course. The optimizer starts again. Keep a comparison on old data to measure forgetting. The [resume check](../../../../tests/test_train_ilm_pairs.py) compared interrupted and uninterrupted CPU weights byte for byte.

## Output

For a photograph use `--source-image page.png` or `--question-image prompt.png`. For one unnamed mark use `--source-glyph drawing.png`. The command writes a JSON receipt and a framed PNG, an HTML sheet and an address packet for each selected strip. Refusals have no fabricated pictures. The original anonymous pixels survive even when transcription is unavailable.

```python
from radial.ilm.paired import Reader
from radial.ilm.train_pairs import camera

reader = Reader.load(weights, weights_sha256, layer=camera("phase"))
field = reader.page(photo)
pair = field.ask(question)
if pair.answer is not None:
    png = pair.answer.png()
    text_if_known = pair.answer.projection.text
    assert pair.first.verify(field.tape)
```

Use the camera from the trained status. `field.compare([question])` retains the scores so they can be decoded with `decode(together=True)` and `decode(together=False)`. The probabilities for the two choices are marginals, not independent measures of correctness. Their product need not equal the joint probability.

The query and page share a learned patch encoder. Soft comparisons let each page position consult all question marks. A single filter operates at distances 1, 2, 4, 8, 16 and 32. Two fixed orthogonal coordinate frames express the predicted widths. This configuration has 79,170 trained scalars and uses another 34,276 in the page filter for ordinary photographs. The parameter counts exclude fonts, stored glyphs, tokenizer data, code and libraries. The output is limited to a pair of extractive spans.
