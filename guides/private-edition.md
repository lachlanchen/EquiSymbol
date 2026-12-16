# Return a corrected writer to an offline page

This research tool replaces the compact writer in an existing EquiSymbol document. Train in Python and open the resulting file locally in a browser. The camera, bank of drawings, page layout, executable and scripts stay in place. A local edition is labelled **EquiSymbol · Local**.

Use a trusted original document with a separately verified SHA-256. It contains executable code. The revision command checks bytes and never runs the supplied document. A digest alone cannot tell you whether the software is trustworthy. Keep training material and the resulting model private.

## Correct an answer

Install the package with its training dependencies. Start with the exact compact `writer.safetensors` and its released digest. Save a [visual draft](visual-drafts.md) in the browser. Use the complete answer you want the writer to produce after correction. The command below assumes that you have made the correction and saved the result as `corrected.png`. Review its end. Training an incomplete draft teaches the model to end there.

```python
from hashlib import sha256
import os
from pathlib import Path
from equisymbol.model import Model

pen = Model.load(os.environ["WEIGHTS"], os.environ["PIN"])
lesson = pen.lesson(Path("corrected.png").read_bytes())
course = pen.workshop(scope="decoder", rate=1e-4)
print(course.step([lesson]))
folder = Path("private/course")
print("Course digest", course.save(folder))
weights = folder / "writer.safetensors"
print("Writer digest", sha256(weights.read_bytes()).hexdigest())
```

A writer learns from gradients. A single update may leave the answer unchanged, and later updates may harm other tasks. Save the parent and evaluate new questions. For a longer course see the [model API](model.md) and [training guide](teach.md).

## Export

Supply the writer digest printed above as `REVISED`. The course digest authenticates the optimizer and manifest for training and cannot substitute for the writer digest.

```sh
python -m equisymbol.revise writer.html --template-sha256 "$TEMPLATE" \
  --weights private/course/writer.safetensors --sha256 "$REVISED" \
  --output private/edition
```

Open `private/edition/writer.html`. Inspect its model card and compare the digest with `REVISED`. The [transfer test](../evidence/stream-v1/ilm/model/return/protocol.md) checks the same weights in both runtimes. The browser has its own arithmetic and input limits. Verify your own cases before relying on a local edition.

Only the compact architecture can use this export. The command writes the inference weights and a small identifier inside the original frame. It does not embed the course, answers, optimizer state or a forecast head. Learned parameters may nevertheless contain information about private examples. The JSON receipt beside the document lists the input and output digests, compressed file size, exact byte range in the uncompressed weights and separate digests for all the fixed components. It also lets you verify a later revision that uses this edition as its template.
