# Reading two questions on the same page

[All scores](reading.json) · [Frozen replies](outputs/freeze.json) · [Translation differences](translation/) · [Test plan](protocol.md)

The eight-layer writer improved news translation relative to Folded. It answered fewer passage questions correctly on all three visible versions of the same 512 articles. The questions, page photographs and limits came from the earlier comparison. These scores describe repeat performance on those pages.

| Input | Folded | Tied |
|---|---:|---:|
| Glyph stream | 314 | 248 |
| Clean print | 245 | 176 |
| JPEG print | 243 | 192 |
| Glyph stream with question erased | 37 | 16 |
| Both questions correct from the glyph stream | 89 | 53 |

The first four lines count exact answers out of 1,024. The last counts articles out of 512. The question improved Tied's score over erasure. Its lower paired limits against Folded were −9.08, −9.18 and −7.32 percentage points on the three visible inputs, missing the prespecified allowance of two points. The [ledger](reading.json) also reports the 508 articles left after excluding pretraining matches.

### Scoring replay

The first scoring process used the paragraph printer directly. It stopped at the 101st article on a thin space. We kept that partial file and repeated scoring with the [same anonymous-space adapter used in the original comparison](../visual-reading/spacing.md). The [replay check](spacing.json) verifies that the first 100 uncompressed records in both files match in all 1,571,936 bytes. The completed pass uses all 4,096 frozen response records. We changed no images, replies or reference strings.

```sh
python -m research.visual_reading.spacing tied_writing.reading daa5f46781d1773139a78fdf5039073eb15bcc639a6689da7540d0f00898b166 b052d1cff17f67bab39dee16877070ba0d605c92d50df21a9a3d7b2b7cefc4e0
```

This command is for a new scoring directory with the authenticated local data. It refuses to overwrite the complete result.
