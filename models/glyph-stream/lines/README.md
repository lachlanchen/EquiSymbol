# A small region scorer for glyph streams

The same 4,550-byte [file](ranker.json) contains Ordered, Single and Layout. Each scores a list of possible regions and returns its ranking. Source boundaries refer to the glyph stream. A caller can supply a picture without a text label. In that case the [answer](../../../evidence/stream-v1/ilm/evidence-sentence/lines/../quotation/) still carries its original cells. Interpreting those cells as text is optional.

In a source checkout, try

```python
from equisymbol import ILM
from radial.ilm.neighbourhood import Ranker, RegionPage

model = ILM()
weights = Ranker.load(
    "models/glyph-stream/lines/ranker.json",
    "2ae9fa88228904bee0bce4aa148da15613c0b5935ae06f966b4c2ef16cb3f6be",
)
first = "Bamboo grows on the hill."
second = "A ferry carries visitors across the river."
source = model.stream(first, second)
regions = ((0, len(first)), (len(first), len(source)))
page = RegionPage(model, source, regions, weights)
ranked = page.rank("What carries visitors across the river?")
answer = ranked.reply(page.tape)
print(ranked.order, answer.projection.text)
print(page.read("What grows on the hill?").projection.text)
```

The first query ranked the second region first. The second query returned the first. This is an authored example. On the [separate transfer measurement](../../../evidence/stream-v1/ilm/evidence-sentence/lines/) the Ordered weights failed to beat layout alone. They require comparable ink across the question and document. Do not treat a forced selection as evidence that a relevant answer exists.

Pass `mode="single"` or `mode="layout"` to `Ranker.load` to use a control. Retrieve another region by passing its zero-based rank to `ranked.reply(page.tape, rank=1)`. Changing the source requires ranking again. The [learner](../../../radial/ilm/coverage_fit.py) uses SciPy only during fitting.
