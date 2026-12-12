# Read from one picture and return another

The input can be a glyph with no text reading. One reference picture defines each possible output. A 908,352-parameter [encoder](../../../../models/glyph-stream/reading/reader.safetensors) places two views of each sign in the same 128-dimensional space. The nearest visual direction chooses a row. The row address travels through the [factor code](../../../../radial/stream_factor_code.py). The output is the picture at that address. The original image stays available even on an error.

Run the following from the repository root. It loads the trained weights on the CPU. No language checkpoint or external API is needed.

```bash
samples=evidence/stream-v1/ancient/outside
python -m radial.stream_image_dictionary \
  --bank "$samples/first-gold.png" "$samples/win-gold.png" "$samples/loss-gold.png" \
  --query "$samples/win-source.png" "$samples/first-source.png" \
  --out /tmp/ink-match
```

The two queries choose rows 1 and 0 in this **three-picture** example. Inspect `selected-000.png` beside `source-000.png`. Both are image streams that carry their cell boundaries in a visible border. Pass a stream back to either argument. The optional `--values` supplies a separate output picture per row, in bank order. This interface operates on the intermediate stream. A plain unframed file is a single cell. Full-page separation is a [separate measurement](../reading/result.json). A nearest match is always returned, even for a query with no good match. Scores and gaps in `match.json` are similarities and score differences.

## Full bank

The [source audit](sources.json) found 29,871 shared ideographs in the font pair and removed 27,546 identities already in either character inventory. Six more had previously seen pixels and four had ambiguous pixels. All 2,315 remaining identities were scored against all 2,315 possibilities, with exactly one reference per identity. Noto Sans CJK supplied the queries. HanaMinA and HanaMinB from the GlyphWiki Project supplied the references. Only the evaluator used their character codes.

| Query | Pairs | Learned features | Normalized pixels |
|---|---:|---:|---:|
| Basic multilingual plane |14|14|13|
| Supplementary planes |2,301|2,298|1,955|
| All |2,315|2,312|1,968|

The paired difference was 14.86 percentage points (95% bootstrap interval 13.39–16.37). There were 345 gains, one loss and two shared errors. The interval covers variation across this repertoire. All examples share the same small set of typefaces, so it says little about a new book, script or writing hand. These are digitally encoded ideographs **outside the two model inventories**. A manuscript without a known reading would lack this automatic correctness check.

| In fixed query order | Input | Learned | Pixels | Intended reference |
|---|---|---|---|---|
|First example|![first source](first-source.png)|![first learned](first-learned.png)|![first raw](first-raw.png)|![first gold](first-gold.png)|
|First gain|![win source](win-source.png)|![win learned](win-learned.png)|![win raw](win-raw.png)|![win gold](win-gold.png)|
|Only loss|![loss source](loss-source.png)|![loss learned](loss-learned.png)|![loss raw](loss-raw.png)|![loss gold](loss-gold.png)|
|First shared miss|![both_wrong source](both_wrong-source.png)|![both_wrong learned](both_wrong-learned.png)|![both_wrong raw](both_wrong-raw.png)|![both_wrong gold](both_wrong-gold.png)|

Moving the reference images moved all 2,315 addresses with the ink. Moving only the output pictures changed every output as specified without changing a single address. Stripping metadata and reading back the framed pixels recovered every answer. The full run with both interventions and the comparison took 305.7 s on one CPU core, including image transport. These results establish controllable visual correspondence. They do not assign a pronunciation, etymology or meaning to an unknown shape.

See the [plan](plan.md), [output hashes](freeze.json), [grades](result.json), [fit](../reading/fit.json), [inference code](../../../../radial/stream_image_dictionary.py) and [command test](../../../../tests/test_stream_image_dictionary.py).
