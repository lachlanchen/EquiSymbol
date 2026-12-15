# Return the original drawing on one CPU

Select this reader when a passage contains an unfamiliar picture. A reply holds the original RGBA cells and their addresses. `Folio.read(reply.png())` reopens the visual sequence. It needs no pronunciation or character ID.

```python
from equisymbol import Folio
from equisymbol.exchange import exchange

model = exchange()
page = model.page("The symbol is ", Folio((drawing,)), ".")  # drawing is a Glyph
reply = page.read("What is the symbol?")
print(reply.origin, reply.projection.cells)
assert Folio.read(reply.png()) == reply.visual
```

Use the source checkout or a distribution containing `equisymbol.exchange`. The original 0.1.0 wheel predates this module. The [381,666 learned parameters](../../../) are selected explicitly. The ordinary reader is unchanged. This reader has no auxiliary prediction head. A caller can attach a separate predictor explicitly. A drawing may have no exact spelling even when the right pixels were returned.

## Replay

[Protocol](protocol.md) · [Measured record](result.json) · [Reproducer](../../../../../../../../research/compare_external_cpu.py)

One CPU core returned the original GPU positions, lengths, stop and pixels on **4,608 of 4,608** requests including erasures and complete original passages. The 30,297 returned glyphs all lacked a supplied projection. The maximum absolute difference in the winning logit was 0.00002289. No answer was changed or regraded. Agreement across devices does not establish that the answers were correct. The reader got all eight selections right on [zero of 128 Chinese cases](../) and [3 of 127 English DROP articles](../drop/).

| Input collection | Requests | Median, ms | 95th percentile, ms | Total reading time, s |
|---|---:|---:|---:|---:|
| CJRC and Quoref | 2,322 | 11.41 | 22.47 | 28.75 |
| DROP | 2,286 | 13.68 | 20.78 | 32.97 |

The first model construction took 1.66 seconds, including local kernel preparation. The timings start at two anonymous streams and include the protected readout and optional projection. They exclude source acquisition and PNG encoding. The verification process also imported the original evaluation software, authenticated both frozen releases and read their saved scores. It peaked at 852,148,224 host bytes with zero swap.
