# Ask for one glyph

A caption, a line of text and one historical sign need different answer formats. Use `Single` when the question specifically calls for **one visible cell**. It can copy any one cell from the question or evidence, or draw any of the writer’s 37,729 distinct squares. No list of possible answers is required.

This Python example needs a source checkout, a camera and a categorical writer checkpoint. Supply the weight path and its documented SHA-256. The question can be a mix of strings, token pieces, images, glyphs and previously prepared scenes, just as for the [ordinary writer](framework.md).

```python
from equisymbol.model import Model
from equisymbol.one import Single

pen = Model.load(weights, expected_sha256, device="cpu")
ask = Single(pen)
decision = ask(question, source=page)
if decision.answer is None:
    print("No unique one-cell answer established")
else:
    decision.answer.original().save("answer.png")
    print(decision.completed.route, decision.completed.logp)
    print("Strict lead over other complete streams", decision.unrestricted)
```

The saved image uses the original width, height and RGBA channels. A copied glyph can be outside every installed alphabet. You can use the result in a new question without converting it to a code point.

```python
if decision.answer is not None:
    next_page = pen.prepare("Give the history of ", decision.answer)
    reply = pen.write(next_page, maximum=64, pictures_only=True)
```

A prepared page tells the writer which pixels belong to one cell. If a photograph contains several signs, inspect the automatic segmentation, for example with `pen.prepare(page).working.visual`. A single crop with two joined strokes can still be a single answer. The model can return the wrong sign or copy part of the question.

## What the scores mean

The decoder adds the probabilities of all ways of producing exactly the same pixels and immediately stopping. Repeated copies of one mark count toward the same answer. A draw and a copy can also coincide, even when they give the next step different visual measurements.

- `completed` gives the winning image, the most probable route to it, the natural logarithm of its **total** probability and the number of routes. A `lift` index is zero-based in the marked page, including speaker positions. A `draw` index is in the drawing bank. Neither index identifies a character.
- `leading` is provisional. The default search checks at most 64 distinct cells in blocks of eight. If the evidence cannot settle the result, `answer` and `completed` are both `None`. Increasing `limit` spends more time without changing the model.
- `unrestricted` means that the winner also strictly beats the upper bounds on every competing finite reply, including the empty reply. A false value is inconclusive. This comparison treats field boundaries and requests for further evidence as visible actions.
- `individual`, `single` and `prefix` expose the strongest individual one-cell action, pooled one-cell action and first visible image respectively. These scores ignore the next stop decision. A longer copy can contribute to `prefix`.

A strict lead concerns the model’s distribution for this call. It is neither a correctness guarantee nor a guarantee about a replay under other arithmetic. The ordinary writer is unchanged. For the blinded comparison, see the [registered procedure](../evidence/stream-v1/page-encoder/writing/glyph-law/quotation/single/protocol.md).
