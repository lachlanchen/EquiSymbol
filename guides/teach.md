# Teach a pen from corrected glyphs

A teacher can leave an unfamiliar sign in an answer, correct the next few marks and train just that ending. The picture of the first sign remains visible even if it has no entry in the pen’s alphabet. A teacher can also specify which interval of an image the pen should copy. A second occurrence with identical pixels gets equal credit as a legal answer.

## Write a course

Use a local UTF-8 file, one JSON object per line. These examples show how to describe supervision. They make no claim about the writer’s predictions.

```jsonl
{"question":"Translate into Chinese. river","answer":"河流"}
{"question":"Which character means water?","source":"山水月","answer":{"copy":[1,2]}}
{"question":["Show the first sign in this pair. ",{"mark":"bronze.png"},{"mark":"seal.png"}],"answer":{"copy_question":[34,35]}}
```

`copy` counts cells from the start of the source and `copy_question` counts from the start of the question. Both start at zero and exclude the end. A copied run counts as one answer event, however many cells it covers. Text counts as one event per printed mark. A stop follows every answer. An empty string teaches a stop immediately.

A single `mark` always occupies one cell. Use `image` on the input side for a whole page. The model’s page layer finds and orders its glyphs. Use the visual stream returned by `pipe.prepare(...).working.visual` to locate an interval on a page. The indices follow the observed cells even when a different reading order was intended. `ink` accepts a previously saved sheet and `tokens` accepts a list of native token IDs. File paths are relative to the course folder. Keep input files and histories in that folder or its subfolders.

To preserve an earlier picture but train a new suffix, use `start`. Here the leftmost event remains visible and the second event and stop are scored. The sign can have any shape.

```jsonl
{"question":"Copy the sign twice.","source":{"mark":"bronze.png"},"answer":[{"mark":"bronze.png"},{"copy":[0,1]}],"start":1}
```

An answer can contain a saved history with `{"history":"previous-reply"}`. Interleave it with text, single marks and copy instructions in an array. For a supervised drawing, the printed glyph must exist in the 37,729-picture Shared bank. For a supervised copy, at least one exact occurrence must be visible in the question or source. A copied picture need not have a Unicode name. When the same printing represents multiple characters, the ink alone cannot identify the intended spelling.

## Fit and resume

Use a local Shared checkpoint and verify its SHA-256 independently. The supplied base must match the camera and other inference assets of the installed version. For the [original comparison](../evidence/stream-v1/page-encoder/writing/glyph-law/shared/fit.json) its digest is `ed99201b0c30a76536f7b10c378ff2d981467f48b66d77a95b66b6f35e0702e6`. Keep the base and choose a new folder for each export.

```sh
python -m equisymbol.teach lessons.jsonl --weights "$BASE" --sha256 "$PIN" \
  --scope decoder --forecast 0.5 --horizon 1 --device cuda --output first

python -m equisymbol.teach more.jsonl --weights "$BASE" --sha256 "$PIN" \
  --resume first --manifest-sha256 "$FIRST_MANIFEST" --device cuda --output second

python -m equisymbol.writer --weights second/writer.safetensors \
  --sha256 "$SECOND_WRITER" --question "What do the marks mean?" \
  --source-image scan.png --output reading
```

Use `manifest_sha256` printed by the first fit as `FIRST_MANIFEST` and `writer_sha256` printed by the second as `SECOND_WRITER`. The same values are in each `training.json`. The starting writer stays fixed in the first two commands, including when the teacher is active. A continuation starts at the first row of the new file with the previous parameter values, optimizer moments, predictor, counters and settings. `--epochs` counts ordered passes over the file provided in that invocation. `--batch` sets the number of rows per update. The last partial batch is trained. Both default to one. The optional GPU flag selects a single CUDA device. Omit it to run on CPU.

The default `actions` scope trains the drawing, action and interval heads. `decoder` also updates the generator. `all` includes the learned page reader. All scopes leave the optical camera fixed. A positive forecast weight with `decoder` or `all` adds a training signal from the direction in which a frozen teacher’s state will move during the supervised reply. The prediction distance is measured in events. No predictor or teacher is needed by the exported pen. This option is experimental. Compare the same data and training time with the weight set to zero.

## Inspect what changed

The checkpoint has a separate `writer.safetensors` for generation and `course.safetensors` for resuming. `updates.jsonl` records the count of actions, drawings, copied runs and copy origins, the summed visual negative log likelihood in nats and the forecast loss. The training receipt fingerprints the visible course without storing the pages or answers. Keep the entire checkpoint private if the examples are private. A small correction course can overfit or impair other skills. Evaluate on separate images, questions and documents before changing the default pen.
