# Opening a visual alphabet in a desktop process

A single CPU thread took 8.10 seconds to compute the optical descriptors and 11.7 milliseconds to restore and verify them. The fixed [index](../../../../../../../../models/glyph-stream/lines/press-f32.safetensors) contains 7,533,072 bytes, of which 7,304,448 are binary32 values. Preparing the file took 9.52 seconds including restoration of the alphabet. The original print atlas and encoder are still required. The artifact contains addresses and visual descriptors. It has no trainable weights.

The [paired run](result.json) started a new Python process for each call and verified both returned drawings and all decisions. Times in seconds include startup, imports, one complete image question or paragraph, the optional projection and writing both views as HTML and PNG. The observations come from the first cases specified in the [protocol](protocol.md).

| Image | Rebuild | Restore |
|---|---:|---:|
| Earlier | 10.462 | 2.235 |
| Browser | 10.235 | 2.069 |
| Paragraph | 2.174 | 2.505 |

The medians were 10.24 and 2.24 seconds. The first paragraph did not require a fallback lookup in the ordinary lazy version. An eager restore can therefore add work on easy images. A client making many requests can retain one object in memory in either case.

In the complete 62-page check, the descriptor tables matched bit for bit, as did all recorded decisions, probabilities, cuts, proposed glyphs and selected pages. The measurement covered 13,646 cells, 918 with optical matches. This equality is for one CPU on the same host. It does not extend to a GPU.

## Use

From the repository root, use the precomputed index with the [visual input layer](../).

```sh
python -m equisymbol.vision page.png --output observation \
  --index models/glyph-stream/lines/press-f32.safetensors \
  --index-sha256 8be5dc237eea94e1f040bf3145e1d69a87fc3899a59433844cd68e88d3a00854
```

To prepare a new index locally, run `python -m equisymbol.registry PATH` once and keep the returned SHA-256 alongside the model configuration. A different machine or library can produce a different file. With no index option the layer computes the descriptors when it first needs them. To bypass rechecking altogether, use `--direct` with no index options.
