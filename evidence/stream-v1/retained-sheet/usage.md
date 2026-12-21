# Reading a document with fewer positions

[Whole-page reader](../open-sheet/usage.md) · [Learning experiment](protocol.md) · [Selection rule](principle.md)

Give the reader a scan, a photograph, or an earlier export of a page. You may also type a passage for the reader to see as an image. Every question about the page goes to a new copy of the same memory. Changing the first answer cannot change the next question's memory.

From a checkout with the [8B reader](../shared-reader/) installed, try a uniform subsample with a local photograph.

```bash
python -m equisymbol.read_page --page poster.png --retain grid \
  --text 'What time does the concert start?' \
  --text 'Where is the concert?' --out poster-grid
```

A typed page requires no image file. Add `--visual` to send each question as a second image.

```bash
python -m equisymbol.read_page --retain small --visual \
  --passage 'Gate 7 opens at noon. Gate 12 opens at three.' \
  --text 'Which gate opens first?' --out gates
```

The ordinary reader with no `--retain` option uses up to 2,560 image positions. The following experimental routes keep up to 768.

| Option | Information used before the question |
| --- | --- |
| `small` | A complete page resized to the lower resolution |
| `grid` | The centres of evenly spaced cells in the large view |
| `contrast` | The strongest second differences in the printed image |
| `mass` | Predicted attention to the page |
| `response` | Predicted attention and the estimated cost of leaving each site out |

The last two require `models/glyph-stream/retained-sheet/estimator.safetensors` and its matching `fit.json` in this evidence directory. The program checks the weights before use. Evaluate these options with the original language weights. For multiple questions on one page the largest savings may come from using a single page state. Keeping 30% of its positions still requires the entire high-resolution vision pass.

## Inspect a decision

The output folder contains the complete page in `source/`, a summary in `answers.json`, and numbered answers in the [ordinary format](../open-sheet/usage.md). Each `answer.eqg` can become a new request through `--glyphs`. You can pass the saved `source/` directory to `--page` to read the same visible material under another policy.

Each white pixel of `sites.png` marks a retained **position**, in the grid of the image seen by the vision encoder. A single position can contain information about other parts of the page. A dark region does not establish that the model missed a word. The full-resolution surface is still in the source export.

In `sites.json`, `shape` gives rows and columns. `keep` gives zero-based row-major indices. For the two learned options, `prediction` has a response and a mass column and one extra row for the remainders. For `response`, the retained indices and the ratio can be checked with exact integers as follows.

```python
import json
from pathlib import Path

import numpy as np
from equisymbol.visual_dialogue.site_budget import minimum, certificate

plan = json.loads(Path("poster-response/sites.json").read_text())
b, m = np.asarray(plan["prediction"], dtype=np.float32).T
selected = minimum(b, m, len(plan["keep"]))
certificate(b, m, selected)
assert selected.record() == plan["certificate"]
assert list(selected.keep) == plan["keep"]
```

Here `poster-response` is the output folder from a run using `--retain response`. This checks the decision for the predicted distributions. Its guarantee does not extend to the correctness of the answer.
