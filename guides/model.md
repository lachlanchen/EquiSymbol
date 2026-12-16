# Read, write and teach a visual model

A single writer can take a typed instruction, a line of print, a token sequence or a sign without a name. It reads a page of glyphs. Its answer is a sequence of drawn shapes and intervals lifted from that page. You can inspect the answer, change a glyph, ask for the next few marks, or train a private copy on the correction. None of those operations needs to convert a historical sign to Unicode.

## Run locally

Install the Python package with its training extra (`python -m pip install --no-build-isolation '.[learn]'` from the checkout). Supply the writer weights separately. Use an independently obtained SHA-256 from the release you want to run. For example the [Shared comparison](../evidence/stream-v1/page-encoder/writing/glyph-law/shared/fit.json) used `ed99201b0c30a76536f7b10c378ff2d981467f48b66d77a95b66b6f35e0702e6`. The following commands use new output folders.

```sh
python -m equisymbol.model --weights "$WEIGHTS" --sha256 "$PIN" \
  --question 'Translate into English. 这是一张图片。' \
  --pictures-only --maximum 32 --output first

python -m equisymbol.model --weights "$WEIGHTS" --sha256 "$PIN" \
  --question 'What is shown here? ' --question-mark sign.png \
  --source-image paragraph.png --pictures-only --output second
```

Open `first/index.html` locally. Inspect the stopping reason in `result.json` before treating an answer as complete. `--question-mark` preserves a whole image as one sign. `--question-image` asks the camera to split it. To keep a visual return between an instruction and the passage beneath it, use the [line-aware input layer](lines.md). The same image and glyph options work for a source. Use `--question-tokens '[...]'` with a JSON array of native content IDs or `--question-ink page.html` for a saved visual page. Repeated parts enter in command order within a field. A wrong cut changes what the writer sees. Use individual marks or a prepared page when you know the boundaries.

For a [portable draft](visual-drafts.md) the output also includes `draft.png`. For example, if the first answer contains at least two decisions, keep its first two, change its first glyph, and continue with a fresh suffix.

```sh
python -m equisymbol.model --weights "$WEIGHTS" --sha256 "$PIN" \
  --draft first/draft.png --through 2 --edit-mark 0=replacement.png \
  --maximum 16 --pictures-only --output branch
```

A decision can cover several glyphs. `--through` counts decisions. The indices in `--edit` and `--edit-mark` count glyphs from zero in the retained prefix. Larger pages keep their full separate files even when they exceed the draft profile.

## Python

```python
import os
from pathlib import Path
from PIL import Image
from equisymbol.model import Model
from equisymbol.draft import Draft

pen = Model.load(os.environ["WEIGHTS"], os.environ["PIN"])
print(pen.inventory())
with Image.open("paragraph.png") as page:
    answer = pen("What does the page say?", source=page, maximum=32, pictures_only=True)

draft = Draft.from_response(answer)
Path("draft.png").write_bytes(draft.png())
prefix = draft.through(min(2, len(draft.history.events)))
suffix = pen.resume(prefix.png(), maximum=16, pictures_only=True)
joined = Draft.from_response(suffix, previous=prefix.history)
```

The saved page is editable. Resuming it recomputes the visible history. If a word was lifted, the draft keeps the grouped glyphs. It cannot identify which identical occurrence originally supplied the ink. A halt adds no glyph. Resuming a complete answer explicitly requests more writing.

### Continue learning

Use a complete, **corrected** draft. Any unfinished suffix will teach the pen to stop there. For a fixed prefix, pass `start` as a count of visible decisions. A copy target needs an exact match on the input page. A mark outside the drawing bank can still be copied or kept as context. A missing target produces an error.

```python
lesson = pen.lesson(Path("corrected.png").read_bytes(), start=0)
course = pen.workshop(scope="decoder", rate=0.0001, forecast=0.5, horizon=1)
print(course.step([lesson]))
manifest = course.save(Path("private-step"))
again = pen.workshop(resume=Path("private-step"), manifest_sha256=manifest)
```

The original pen stays fixed. Use the original parent and the receipt digest to restore the optimizer. To serve the new weights, load the exported `writer.safetensors` with its own digest. See [correction courses](teach.md) for the JSONL format. Use `python -m equisymbol.model teach` with the same arguments for either width.

This loader recognizes the drawing head and decoder size. It cannot infer training history or language quality from tensor shapes. Compact and full Shared writers accept the same input operations and train without a separate teacher at inference or correction time. The training-only forecast module predicts a future state of the local model. The continuous Address writer also requires the registered projection in its feedback loop. Optional text readings have separate costs. Keep private drafts and derived checkpoints local and compare both new tasks and retained abilities before replacing a working model.
