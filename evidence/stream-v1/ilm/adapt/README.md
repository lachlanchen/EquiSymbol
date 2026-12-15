# Teaching a reader from new glyph streams

A training file can mix pages, questions with marked answer spans and paired printings. At each step the reader sees the glyph pictures without their names. The same trained reader works on a CPU and returns original glyphs by address. An optional predictor estimates hidden visual representations. Neither branch trains the separate free writer.

## Run a small course

Use the [input libraries](../../../../requirements-ink.txt) and [Torch](../../../../requirements-stream.txt). From the repository root the following commands exercise the complete file interface, including one interruption. The four [example records](examples.jsonl) illustrate the syntax. Testing on them checks the interface only.

```sh
f=evidence/stream-v1/ilm/adapt/examples.jsonl
d=my-reader
python -m radial.ilm.train "$f" --output "$d" --batch 2 --press trained --until 1
s=$(sha256sum "$d/status.json" | cut -d' ' -f1)
python -m radial.ilm.train "$f" --output "$d" --batch 2 --press trained --resume "$s"
p=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["weights"])' "$d/status.json")
python -m radial.ilm read --weights "$d/reader.safetensors" --sha256 "$p" \
  --press trained --question 'Who moored the ferry?' --source 'Nell moored the ferry.' \
  --output "$d/answer"
```

For a new course omit `--until` and use a new directory. Use `--device cuda` on one bfloat16-capable card. Run the same command with the printed `--resume` digest to continue after interruption. Keep that digest separately if another party supplies files. The CPU test compares uninterrupted and resumed exports byte for byte. GPU kernels can vary. For **additional data** start a new course with `--weights "$d/reader.safetensors" --sha256 "$p"`. This retains learned coordinates and initializes a new optimizer and moving target. It cannot prevent forgetting. Keep a separate evaluation set from earlier courses.

## Prepare a file

Put one JSON object on each line, with a distinct `id`. A `source` is required. The optional `question` uses the same formats.

| Field content | Example |
| --- | --- |
| Typed text | `"渡口"` |
| Native tokens, partner byte merges or base64-encoded byte pieces | `{"tokens":[10941,441]}`, `{"qwen":[0]}`, `{"bytes":["5rig","5Y+j"]}` |
| Photograph for automatic segmentation | `{"image":"page.png"}` |
| One indivisible glyph | `{"glyph":"cut.png"}` |
| Framed PNG or exported address sheet | `{"frame":"cells.png"}`, `{"stream":"answer.html"}` |
| UTF-8 file | `{"file":"line.txt"}` |
| A mixture, in order | `["A ",{"glyph":"unknown.png"}," B"]` |

Keep media under the directory containing the JSONL file. Use relative paths. Unknown marks can remain unnamed. Text uses the system shaper by default. With `--press trained` each supported Unicode scalar gets one cell in the original training press. Shaping, camera segmentation and ligatures can give different cell counts. Check the output of `Input(press).stream(...)` before attaching labels. Each training view accepts at most 960 question and source cells in total. The unprompted form reserves one of them for a blank question.

* Give any correct spans as `"spans":[[2,6],[10,14]]`. Indices count source glyphs from zero, stop before the right endpoint and include spaces. Intervals must be distinct and each must fit in 96 glyphs. The loss sums the probability of all listed correct answers.
* Omit `spans` to train by predicting the hidden representation alone. Without a question the target is the full representation. This also permits pages without transcriptions.
* Supply a second view in `other`. It inherits the question if omitted. Each view has its own answer coordinates. By default matching indices describe the same content. For other groupings give increasing pairs of exclusive `ends`. For example, the last two groups of the clock record match “p” to “p.” and “m” to “m.”. Every group has positive length in both printings. The final pair closes both sources.

## What changes during learning

The [learner](../../../../radial/ilm/learn.py) hides the same groups in both views and predicts one vector per hidden group. A group has one vote even if the camera cut it into multiple cells. The default target is the **difference** in a moving encoder's state with and without the visible question, taken from the other printing when present. The prediction path cannot see the hidden glyphs or their matching features. `--objective whole` keeps the full target, `same` uses the current printing and `detached` trains the predictor without its gradient entering the reader. `--coefficient 0` runs only answer learning. Both controls without a predictive gradient require at least one labelled view in every record.

The default initialization reuses the [Together reader](../../page-encoder/glance/parallel/) from the offline edition. `--init scratch` starts fresh. Training uses batches of up to 16 records, shuffle and mask seeds, AdamW, separate gradient clipping and a moving encoder. The [large comparison](../../jepa/protocol.md) has its own fixed schedule and paired-answer penalty. This general training command uses a constant rate and allows unlabelled and differently grouped material.

The [command](../../../../radial/ilm/train.py) checks every record and its actual glyph pixels before and during training. A status file identifies the input order, visible material, initialization, learning code and settings. Each intermediate checkpoint also carries the optimizer, target, random streams and update cursor. The terminal export contains the student and, when trained, the prediction head. The [portable CPU reader](../portable/) can ignore the latter.
