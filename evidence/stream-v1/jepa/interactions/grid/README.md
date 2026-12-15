# Which part of a page changes with the question?

A page mark can have a distinctive shape regardless of the question. A question can also add the same offset to every mark. To isolate what changes *between* marks, measure each region under each question, then subtract the additive effects. At four questions and 64 regions, this calculation used 256 vectors in place of 12,096 distinct comparisons. On eight training paragraphs it agreed with explicit enumeration in both value and derivative.

## An exact reduction for a complete grid

Let $X_{ij}$ denote one hidden coordinate of the response to question $i$ at site $j$. Define

$$D_{ikjl}(X)=(X_{ij}-X_{il})-(X_{kj}-X_{kl}), \qquad R_{ij}=X_{ij}-\bar X_{i\cdot}-\bar X_{\cdot j}+\bar X_{\cdot\cdot}.$$

All row and column sums of $R$ vanish. Removing additive terms leaves every $D$ unchanged. For two such fields with $q$ questions and $s$ sites, the [kernel-checked identity](../../../../../research/formal/InteractionGrid.lean) yields

$$\sum_{i,k,j,l} D_{ikjl}(X)D_{ikjl}(Y)=4qs\sum_{i,j} R_{ij}(X) R_{ij}(Y).$$

Apply the identity separately to every hidden coordinate and sum. Dividing by $q(q-1)s(s-1)$ averages over unequal ordered choices. The omitted diagonals contribute zero. Thus scaling each centred field by $2/\sqrt{(q-1)(s-1)}$ preserves the mean inner product and both mean squared norms. This gives the same cosine of the concatenated differences even with the same lower bound on each root mean square norm. The reduction requires a complete rectangle with uniform weighting. Directional cosines averaged separately give a different objective for a general rectangle. The [two-question loss](../protocol.md) is unchanged.

## Cost in an existing encoder

The first four eligible [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) and four [CMRC 2018](https://github.com/ymcui/cmrc2018) training paragraphs supplied the inputs. Four questions shared one partition per paragraph. The target field came from erasing the question, with its length retained. No answer was required. Each time below is the median over four medians of eleven one-core loss and backward passes per grid. Both fields were already available. The distinct baseline precomputes unordered pair indices and reuses question differences across sites.

| Regions | English grid, ms | Distinct / grid | Chinese grid, ms | Distinct / grid |
|---:|---:|---:|---:|---:|
| 8 | 0.159 | 1.63× | 0.156 | 1.52× |
| 16 | 0.225 | 3.37× | 0.223 | 3.26× |
| 32 | 0.294 | 9.10× | 0.325 | 7.41× |
| 64 | 0.454 | 34.61× | 0.490 | 31.30× |

At 64 regions, computing the two fields took another 131.2 ms in English and 143.5 ms in Chinese. Adding these medians gives estimated ratios of **1.12× and 1.10×** for the two stages together. These estimates exclude text shaping, region pooling, backpropagation through the encoder and the optimizer. Timing ordered pairs including duplicates instead would inflate the apparent advantage to more than 300× for the loss itself. Across all 32 grids the largest loss difference was $7.28\times10^{-14}$ or less. The largest absolute gradient discrepancy was below $7.25\times10^{-16}$. The [registered test](protocol.md) passes. No improvement in answer quality follows from this measurement.

## Use

With the repository on the Python path, `grid.encode` accepts a [predictive reader](../../../../../radial/ilm/forecast.py), several questions and a page. It keeps one window plan based on the longest question, and returns one vector per original position, question and channel. Region bounds are half-open offsets in the glyph stream. Labels are detached before the encoder sees a cell.

```python
from radial.ilm import grid

answer = grid.encode(model.predictor, questions, page.tape)
A = answer.regions(bounds)
B = grid.encode(model.predictor, questions, page.tape, kind="erased").regions(bounds)
distance = grid.align(A, B)
```

For learning, pass tensors from a differentiable forward pass directly to `grid.pool` and `grid.align`. The inspection path above runs with gradients disabled. The two inputs must agree in site order and channel count. Keep the original glyphs to recover the visual form. The projected activations alone cannot reconstruct question-independent ink.

[Implementation](../../../../../radial/ilm/grid.py) · [Seven tests](../../../../../tests/test_ilm_grid.py) · [Measurement](../../../../../research/check_ilm_grid.py) · [All timings and source hashes](result.json). Lean 4.12 checked the six declarations in the standalone file with `propext`, `Classical.choice` and `Quot.sound`. The proof covers the real identities. The numerical check covers the binary64 computation on these inputs.
