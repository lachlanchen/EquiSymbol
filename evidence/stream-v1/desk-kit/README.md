# A Book desk that runs from one folder

[CLI](../../../equisymbol/desk_files.py) · [Interactive desk](../visual-phrases/study/) · [Offline installer](../../../research/desk_kit/install.py) · [Checks](../../../research/desk_kit/verify.py)

Open a picture once and ask several questions. Each reply can become an input to the next request. A picture can travel through the same interface as a word even if it has no name in the character table.

## Use an installed copy

Set `D` to the directory containing the installed `inventory.json`. The examples below work from an empty folder outside the installation. Each output directory must be new. To use a browser, run `python "$D" serve` and open its loopback address on this computer.

```bash
python "$D" find --image "$D/examples/print.png" \
  --question "Who wore a coat?" --question "What color was the coat?" \
  --output print

python "$D" find --packet print/source-page.eqg \
  --question-packet print/q1-question.eqg \
  --replace "2=@$D/examples/mark.png" --output edit

python "$D" find --packet edit/q1-answer.eqg \
  --question "Who wore a coat?" --output reread

python "$D" find --text "星期三，小陈把明信片寄到了杭州。星期五，小林把画册送到了上海。" \
  --question "谁把明信片寄到了杭州？" --output postcard
```

The first request starts with a photograph or a scan. The detector chooses its own rectangles and spaces. The second example reuses the working stream, substitutes one drawing at a zero-based address and keeps both versions of the input. For the original photographic evidence in the edited request, give the original `--image` again with the same `--replace` argument. A packet carries the marks themselves. Page coordinates belong to the observation that produced them.

For native IDs use `--tokens '[...]'` with a JSON array. Use `--frames` with a JSON list of framed PNG paths in order, `--walsh` with a coded stream or `--mark` with a single drawing. The corresponding question flags include `--question-tokens`, `--question-image` and `--question-packet`. Read `find --help` for the full interface.

## Inspect the answer

Each result includes the observed geometry if available, model fingerprint, decision, stop, optional spelling and a file index. `q1-answer.eqg` is the first working reply. `q1-evidence.eqg` contains the source rectangles selected by the reader. `q1-answer.png` and any subsequent numbered sheets carry recoverable original pixels. Use the ordered frame list in `result.json`. Each exported packet and PNG is decoded during the write. A null spelling means at least one shape had no unique name. A failed selection has a status and no invented fallback answer.

`find` chooses a single interval. A quotation can be wrong even when every pixel survives. The separate `generate` command uses the experimental free writer. Check its actual output before relying on it. The optional `compose` command requires a separately trained illustrated writer. In a private edition with a catalogue, `--lookup` lets the learned title reader open an article for the first question. Subsequent questions in the same call refer to that article. When no article is available the result records the failed lookup.

## Build for local use

Start from the checkout with authenticated local weights and the [reading kit prerequisites](../reading-kit/). The repository by itself contains no fitted phrase reader. The installer uses hard links to immutable assets on one filesystem. Keep the installed folder read-only. For a transfer to a separate disk use `--copy` and keep all hidden directories. The catalogue option adds the private training index and its pictures. Leave it out when only supplied-page reading is needed. Do not redistribute private assets.

```bash
D="$PWD/.local/stream-v1/desk-kit/release"
python -m research.desk_kit.install \
  --manifest .local/stream-v1/visual-phrases/bound/model.json \
  --sha256 93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc \
  --cpu-proof 1c9cc5d35c753688fcbf8b0a0e7ba4ec443c36297c231a08c8691ad5b1d5e8e4 \
  --out "$D"
python "$D" check
```

An independent SHA-256 of the entire inventory can be passed to `check`. The installer accepts an optional measured long-page decision for this same model. Short fields are limited to 960 marks including the question. Use a computer with the dependencies installed, including the Python packages used by the camera. The runtime does not download libraries or model weights.
