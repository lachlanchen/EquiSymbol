# Writing in pictures

[Model](../../../equisymbol/tied_language.py) · [Command](../../../equisymbol/write_tied.py) · [Comparison](protocol.md) · [Checks](interface.md)

The question may contain a scanned page, an unfamiliar picture and a typed instruction. The writer sees them in order as visual marks. It can paint one stamp, lift a run of incoming marks, return a control event or stop. The answer is a strip of pictures. Every copied cell has an address in the input. A drawn stamp has none.

The command below needs the local **trained** writer, its trusted SHA-256, the two optical projections, the joint camera and the visual alphabet. A source checkout alone is insufficient. Use the same file digest for all tasks. This interface uses one learned body without a separate reader for locating answers. It never runs an external language model or substitutes a reply from a collection.

```bash
python -m equisymbol.write_tied --sha256 "$WRITER_SHA" \
  --question-image page.png \
  --question $'\nWhere does the journey begin?\nAnswer briefly using the passage.' \
  --output first

python -m equisymbol.write_tied --sha256 "$WRITER_SHA" \
  --question $'Translate into English.\n' --question '船已经到港了。' \
  --codes --output second
```

With `--question-image` the camera finds the lines and glyph boundaries. It expects upright horizontal text. To treat one isolated picture as a single cell, use `--question-mark`. The order of repeated fragments matters. The command also accepts native token IDs as a JSON array, a Walsh packet, a saved ink sheet or an ordered list of numbered PNG frames. Each can join the prompt or occupy a second field using the corresponding `--source` option. The second field enters a separate role in the model. The passage tests used the first layout above. Use `--help` for all options.

## Read the response

* `result.json` records the observed and working streams, cuts, visual decisions, stop, action boundaries, exact citations and checksums. A limit means the model did not finish. A request for a lookup is recorded without executing it.
* For a visible response the folder contains `answer.html` and one or more numbered PNGs. These preserve the glyph boundaries and pixels. The preview serves only for display.
* The optional reading lists exact glyph matches and separates the spelling head's suggestions. For a drawn character without an exact match it requires at least 0.8 confidence. An unresolved mark makes the full string unavailable. Confidence does not establish that an answer is correct. Use `--pictures-only` to omit this step entirely.
* `--codes` saves a balanced orthogonal signal when the text has a complete reading of one to 1,024 native tokens. This transport is redundant. It has no effect on the writer's logits. Feed the file back with `--question-walsh`. For an unnamed answer use `--question-ink first/answer.html` to preserve the picture itself.

## Intervene on a cell

A single visual substitution such as `--replace question.12=@mark.png` changes cell 12, counting from zero. The working view changes but the measured source survives in the evidence view. Use `--history first --through 3` with the original prompt to replay the first three output events as feedback and let the writer continue. An entire lifted run counts as one event. You can use `--replace history.0=水` before continuing. The prompt must fit 4,096 positions with role markers. The prefix and requested continuation must fit 2,048 events.

The default is one CPU thread. When present, the verified local CPU table reuses the published optical measurements. It cannot be used on the GPU. Loading a model from Python once and reusing it avoids restoring the same weights for each request. Output folders contain real input data and may be sensitive.

## Running one question at a time

The [one-core test](interface.json) used two translations, one in each direction, and the first article in each of four collections. We read each article as a glyph stream, a clean print and a JPEG. The 14 individual outputs all ended naturally. Their pixels and stops matched the batched evaluation. Running a second process without a spelling projection reproduced all fourteen individual action sequences. On the two translations, typing, token IDs, the Walsh code, the saved strip and the individual anonymous images produced identical ink.

The full numerical traces differed between batches and individual requests on every example. A [field-by-field comparison](actions.json) checked all 137 actions. The action types, span endpoints, offsets, widths and tie counts agreed throughout. The chosen score differed 62 times. The log score of the selected span (the `address` field) and the bound on the next candidate differed 13 times each. The number of candidates inspected differed eight times. The strict `same_decisions` field in this comparison counts equality of every field except `logp` and `next_bound`, including the span score and the search effort. Only one request met that stricter condition. The [event definition](../../../radial/stream_visible_steps.py) distinguishes the span score from the integer endpoints.

Median time was 3.78 s starting a fresh command and 0.94 s saving a bundle with an already loaded writer. The median time in the warm answer call was 0.71 s. These figures mix very short and long replies on fourteen inputs and exclude browser transport. The process peak was about 1.68 GiB. The full audit reached the 8 GiB memory limit including filesystem cache and used zero swap.
