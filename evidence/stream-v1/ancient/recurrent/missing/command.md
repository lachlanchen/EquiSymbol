# Return an original picture when a name is missing

Start with two or more reference glyphs. The following example uses Hanazono reference pictures and two Noto queries from the [previous comparison](../../outside/). Each file is a single glyph. Run the command from the repository root.

```bash
g=evidence/stream-v1/ancient/outside
python -m radial.match_strokes \
  --bank-glyph "$g/first-gold.png" --bank-glyph "$g/win-gold.png" --bank-glyph "$g/loss-gold.png" \
  --query-glyph "$g/win-source.png" --query-glyph "$g/first-source.png" \
  --output my-signs
```

* Open `my-signs/query.html` to see the supplied ink and `nearest.html` for the nearest reference images. A visual resemblance may be misleading.
* `answer.html` and its numbered PNG sheets show the actual return. Preview mode keeps the input image. To assume that every mark has a match, use `--forced` with a fresh output directory. To accept only proposals that exceed a measured threshold use `--profile FILE`. The [finite experiment](proof.md) covers its own identities and score lists only.
* `addresses.bin` carries the chosen reference address or the single extra operation that returns the source picture at the current position. The ordered gallery and query hashes, first-choice scores, margins, decisions, projected readings and output hashes are in `result.json`. `--packet` adds EQG output for the three streams.
* Feed the answer into another call with `--query-stream my-signs/answer.html`. Use `--query-image` for an uncut page, `--query-glyph` for one picture, `--query-frame` for an exact sheet, or `--query` for typed text. The corresponding `--bank` forms specify the reference order. All choices accept repeated parts in command order. A gallery is limited to 4,096 entries. The input layer keeps the same limit and 32 megapixels per stream. An automatic cut can make a mistake before matching.
* `--query-tokens` and `--query-qwen` accept local integer ID lists. `--query-bytes` takes a JSON array of base64-encoded byte pieces. The layer first combines partial UTF-8 characters and renders the resulting text. Keep part boundaries consistent for pixel comparisons. For example, shaping 字A in one run can give the A a different face than shaping each piece separately.
* Optical processing sees anonymous pictures. A text projection uses only readings attached to the chosen bank or query cells. If any reading is absent the complete text and token lists stay null. `--qwen-output` requests the optional Qwen content IDs when the whole reading is available. No language engine is invoked.

The default encoder is the 908,352-parameter eye. An alternative binary must be supplied with both `--eye` and `--sha256`. A cutoff profile is a JSON object with `eye` (filter file SHA-256), `gallery` (ordered picture fingerprint reported by the tool), `rule` (`ratio` or `cosine`), `cutoff` (numeric) and an optional `study` digest. Reordering or changing a reference invalidates the profile. A tie in similarity keeps the query in this mode. Preprocessing, any segmentation model, the reference gallery and stored vectors have costs of their own.

[Program](../../../../../radial/match_strokes.py) · [Return and verification](../../../../../radial/stream_lost_signs.py) · [Interface tests](../../../../../tests/test_match_strokes.py)
