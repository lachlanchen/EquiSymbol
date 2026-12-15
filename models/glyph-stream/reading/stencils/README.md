# Read a supplied alphabet from its pictures

The reference [album](album.png) has 801 ideographs, one image per entry, arranged as a machine-readable page. The two columns below show different printings of each query. The first three rows have an entry in this album. The last two do not.

![Two printings of five glyphs](sample.png)

From the root of the repository run the following command. Use a new destination each time.

```bash
g=models/glyph-stream/reading/stencils
python -m radial.match_strokes \
  --bank-frame "$g/album.png" --query-frame "$g/sample.png" \
  --profile "$g/large.json" --packet --output example-signs
```

Open `example-signs/answer.html` and compare it with `query.html` and `nearest.html`. When the reader declines a match, the answer shows the original picture. The fifth row is a real failure. It returns an incorrect reference for both prints. `result.json` records the score, choice, address and image hashes. `answer.eqg` can be read by passing it to `--query-stream` on the next call. No character name is required.

The [2% profile](large.json) binds this exact album and the [original weights](../reader.safetensors). Changing the order, even with the same pictures, invalidates it. On the fixed test it replaced at least one print incorrectly for 4 of 648 absent identities. It recovered both prints correctly for 727 of 801 represented identities. A new collection needs its own calibration.

## Small filter for complete collections

When the corresponding sign is guaranteed to be in your collection, try the 8,004-parameter [optical filter](eye.bin) with forced selection. The command below uses a paired change from the earlier test. It selected the correct second entry in this group of four. The same query failed with all 2,315 references, so the small example overstates performance on a crowded page.

```bash
d=evidence/stream-v1/ancient/recurrent/examples
g=models/glyph-stream/reading/stencils
python -m radial.match_strokes \
  --bank-glyph "$d/original-gain-reference.png" \
  --bank-glyph "$d/original-loss-reference.png" \
  --bank-glyph "$d/original-both-reference.png" \
  --bank-glyph "$d/original-neither-reference.png" \
  --query-glyph "$d/original-loss-source.png" \
  --eye "$g/eye.bin" --sha256 b9b02db1e2d4c116a5ce640412e944de3e51fd0e227999d5bfbbb5ec84e85b63 \
  --forced --packet --output four-signs
```

Remove `--forced` for a preview that always returns the original glyphs while showing nearest neighbours. The small model's automatic replacement criterion failed with missing entries. The package has no cutoff for that use. The [full-bank study](../../../../evidence/stream-v1/ancient/recurrent/) and [missing-entry study](../../../../evidence/stream-v1/ancient/recurrent/missing/) give counts, uncertainty and timings. [All supported inputs and exports](../../../../evidence/stream-v1/ancient/recurrent/missing/command.md).

The album and reference examples are renderings of HanaMinA and HanaMinB from the GlyphWiki Project. The queries are renderings of Noto Sans CJK and Noto Serif CJK ExtraLight HK. The page borders store image dimensions only. No font files or character codes are embedded in the input sheets.
