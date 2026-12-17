# A page that can be reopened and edited

[Protocol](protocol.md) · [Reading study](../visual-roles/) · [Page model](../../../equisymbol/illustrated_pages.py) · [Verification](../../../research/illustrated_pages/replay.py) · [GPU](cuda.json) · [CPU](cpu.json)

A page starts as a photograph or an ordered stream of signs. The camera locates printed marks and drawings **before the first question**. Ordinary observations keep the optical direction and its normalization. Each detected drawing retains the image, position and visual representation of its original crop. An unknown mark can occur in a question as well. Two identical pictures receive the same temporary comparison index within that question. This index is never added to the vocabulary.

The reader operates on an editable layer. Replacing a sign recomputes its visual feature and correspondence to the question. The original crop and coordinates remain available. Passing `None` as the replacement restores the observation. A page can be the input to a second question without repeating the camera pass.

Neither candidate passed the original learning criteria, so the replay uses the six-block Base and the pooled camera. The reading task here is to quote a pictured region. Reproducing an incorrect answer still counts as successful agreement, and has no value as evidence of improved reading accuracy.

### Question-blind replay

Panel | Openings | Detected drawings | Ordinary and erased responses | Different answers | Largest absolute probability difference | Median complete two-question session
---|---:|---:|---:|---:|---:|---:
Mixed study | 1,280 | 3,526 | 5,120 | 0 | 0.00000066 | 13.73 ms
Ordinary retention study | 770 | 7 | 3,080 | 0 | 0.00000072 | 13.09 ms

These measurements use one GPU and include reading the page bytes, the first two intact answers, and device synchronization. Control questions, output hashing and checking the archives were timed separately. This implementation has no speed claim. The ordinary pages had seven drawing detections although the page generator added no illustrations.

A check of ten pages with detected drawings changed the input features on just the edited mark. The answer records changed, though none of the ten chosen intervals moved. All original addresses and evidence were recovered, and a separate open page was unaffected. The check does not imply that an arbitrary edit induces the desired answer.


### Independent CPU check

For the first 48 mixed sessions and eight ordinary sessions the CPU reproduced all 96 and 16 original question records, including the erased controls, respectively. Median times per intact two-question session were 520 ms and 2.574 s. These small prefixes differ in content. Their timing does not estimate the full study's CPU cost.

The same short passage and question were then presented in sixteen combinations of four formats. Typed text, an in-memory glyph stream, its framed image and a serialized stream all produced the same answer bytes. A separate proportional print was read through the camera. This checks transport, including an observation outside the regular grid. It supplies no additional correctness grades.

### Reading a local page

The [Base manifest](../visual-roles/release.json) authenticates a local installation. The training assets and article contents stay private.

```python
from pathlib import Path
from equisymbol.illustrated_pages import Surface

reader = Surface.load(
    ".local/stream-v1/visual-roles/base.json",
    "5075265dcb5563729b1884f76356cbcae24cc96e1d420302182fba8f06b6ebd6",
)
page = reader.open(Path("article.png").read_bytes())
answer = page.ask("Who spoke first?")
glyphs = page.slice(0, len(page))
second = reader.open(glyphs).ask("What did they say?")
```

Both requests search for a quotation already visible in the supplied source. The reader can select a wrong passage and does not verify whether the question is answerable.
