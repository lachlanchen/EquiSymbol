# Reusing a visual page across questions

[Prediction study](protocol.md) · [Equations](learning.md) · [Reader](../../../equisymbol/retained_language.py) · [Measurements](../../../research/page_first/measure.py)

Each page stores a language representation of its runs, the earlier visual features for each mark and the optical data of the original reader. No question or answer enters the page representation. A question takes the same first three layers separately. Two final layers can compare the whole question with every page position. The answer still consists of the marks selected from the source.

On a released Page or Predict model, an application can open a new image as follows.

```python
from pathlib import Path
from equisymbol.retained_language import Library

engine = Library.load(manifest, checksum, device="cuda:0")
page = engine.open(Path("page.png").read_bytes())
first = page.answer(question)
second = page.answer(another_question)
print(first.spelling().text, first.left, first.right)
answer_ink = second.visual
```

Typed material and glyphs take the same path after measurement. A replacement such as `edited = page.replace(i, mark)` creates a new working copy and recomputes the page representation. `edited.replace(i, None)` restores the original mark. Use `page.slice(start, end, original=True)` for the input as it arrived.

The CUDA implementation records fixed workspace sizes and chooses the first one that fits the real page. The question block allows 128 positions. Longer questions that still fit the complete 960-mark field use ordinary execution. Each retained page owns its own results. A serial engine shares scratch buffers across calls. Memory reports account separately for the language tensors, scan and working indices.

## Conditions for reporting speed

If neither separated reader meets the quality conditions, use Page for a diagnostic comparison only. Authenticate the original 1,428 ordinary answers and their pixels, compare each cached result and check three repetitions of the timed subset. A full session includes parsing the PNG, locating the lines, storing the page, two sequential requests and reading both replies. Measure opening separately while still charging it to the first answer. Keep the clock running through the device barrier. Each session opens a new page. The earlier measurements of the six-block reader and the larger model on the same board remain fixed.

Compare each print on the English and Chinese collections together. Require a reduction in both median session and median pass time relative to the open six-block reader. Also report the later [optimized reader](../reading-schedule/). For the hundredfold comparison require the absolute spelling safeguard against the generator as well as retention against the six-block reader, agreement on all cached and ordinary outputs, stable repeats and both clocks on both prints. Report the subset on which both generated replies ended naturally separately.
