# Continue a reply from one picture

A reader can edit an ordinary picture of a reply. For a writer to continue it, the writer also needs the question and the boundaries between steps. A **draft** keeps those in the visible image. The next call can use a different writer. No name is required for a mark.

### In the local glyph writer

Choose **Save PNG** for just the reply. Choose **Save draft** to include the question, any source passage, and the visible history. Select a mark first to stop the draft at that step. A substitution in the edit field applies to that draft. A copied strip stays together, even if you select its middle character.

Open the **Draft** tab, select the original draft PNG and choose how many steps to keep. Zero reuses just the inputs. Choose **Continue** or click a mark to branch from it. A completed answer may stop again immediately. An earlier step leaves the writer more freedom. The grey outline marks retained steps. A restored strip no longer claims a location in the original question or source.

A draft contains readable input and output. Treat it as a copy of the page, including transparent pixels. Keep private documents on your own machine. A draft has no authentication and cannot establish authorship or accuracy.

### From Python

Use a source checkout with an installed camera and a categorical visual writer. `weights` is a checkpoint file and `expected` is its published SHA-256. These examples use the regular page writer. No dictionary, text readout or language server is involved.

```python
from pathlib import Path
from equisymbol.writer import load
from equisymbol.draft import Draft

pen = load(weights, expected, device="cpu")
answer = pen.write("Translate into English.\n这是一张图片。", maximum=24, pictures_only=True)
one = Draft.from_response(answer)
Path("working.png").write_bytes(one.png())
```

Pass a `Folio` of original RGBA rectangles instead of the string for a visual question. Both paths save exactly the anonymous working inputs. The filename has no meaning to the writer. To try a different continuation, keep the first two steps or fewer.

```python
saved = Draft.load(Path("working.png").read_bytes())
branch = saved.through(min(2, len(saved.history.events)))
suffix = branch.resume(pen, maximum=32, pictures_only=True)
joined = Draft.from_response(suffix, previous=branch.history)
Path("branch.png").write_bytes(joined.png())
```

For an edit use `branch.history.replace(position, mark)` to produce another history, then `Draft(branch.question, branch.source, history)`. Positions count visible glyphs from zero. `through(n)` counts complete steps, including lookups and field breaks. A stamp is a drawing with 16 by 16 opaque grey samples. A new full-colour mark goes through the camera as a strip. Edit the working page only if it is appropriate to change the question or the source.

### From the browser API

The self-contained writer exposes the same visual operation. Here `file` is the selected PNG and the return value is a new PNG Blob.

```js
async function branch(file) {
  const pen = window.EquiSymbolWriter
  const { question, source, history } = await pen.openDraft(file)
  const prior = history.slice(0, 2)
  const next = await pen.write(question, { source, history: prior, maximum: 32 })
  return pen.saveDraft({ question, source, history: prior.concat(next.events) })
}
```

### The frame

Read from left to right, then down. Each tile has one coloured bar immediately above its image. Green begins a camera strip and mint extends it. One strip is one decision. The writer consumes a drawn stamp directly. For a camera strip it measures the first mark, the average image, the last mark and the width. Grouping thus matters even with identical ink.

| Bar | Role | Payload |
| --- | --- | --- |
| Blue `#3156AA` | Question | At least one image |
| Gold `#CC8F19` | Source | Optional evidence |
| Orange `#BE4723` | Stamp | One 16 × 16 drawing |
| Green `#0A6950` | Start | First image of a strip |
| Mint `#6BBF9C` | Continue | Another mark in the same strip |
| Purple `#8341A6` | Lookup | Solid 3 × 3 purple tile |
| Charcoal `#3C403F` | Field break | Solid 3 × 3 charcoal tile |

All bars are opaque. The top row of colour swatches gives the version. The surrounding rulers give tile dimensions. The loader strips the bars, checks every ordinary frame pixel and parses the roles. There is no text layer or state vector. A terminal halt contributes no history. Strips store their actual pixels and carry no source pointers. The mapping preserves the anonymous working inputs modulo this deliberate loss of provenance.

Use a single 8-bit RGBA PNG with no ancillary chunks or interlacing. Changing a glyph in place is permitted. Scaling the sheet, repainting transparent colours or using a lossy format can destroy information. The portable profile allows up to 960 tiles in total, 128 pixels on either side of a tile, 256 steps, five megapixels, 16,384 pixels on either side of the sheet and a 24 MiB file. A full 256-step history can be viewed and shortened. A continuation needs at least one free step. Larger projects can keep their [Python history and separate page](../equisymbol/continuation.py).

The [registered test](../evidence/stream-v1/page-encoder/writing/glyph-law/student/browser/drafts/protocol.md) compares input equality, continuation within one runtime and agreement between runtimes separately. Even identical history can lead to different later decisions under changed weights or numerical precision.
