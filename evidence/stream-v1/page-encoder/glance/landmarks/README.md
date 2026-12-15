# The evidential weight of a repeated visual pattern

The same short sequence may occur ten times on the page but only once in the question. How much support does it provide for an answer nearby? **Budget** gives each distinct sequence one unit on each side and divides it among its occurrences. **Copies** gives a unit to every matching occurrence. Sequences are compared directly in the anonymous visual stream, at lengths 1, 2, 4, 8 and 16. Along with their mass, each occurrence reports the mean position on the other side. A reader can then use evidence from the left and right of an answer without seeing any character names.

The [calculation](derivation.md) yields 110 measurements per cell, with integer accumulation before normalization. Two linear maps add 10,560 trained weights to the 381,666 in [More](../parallel/), for 392,226 in total. Both continuations lasted 14,830 updates on one RTX 4090 D. The first attempt stopped before any update because the initialization comparison mixed gradient modes. The [corrected comparison](initialization.md) checked the same two initializations in both modes. See the [training design](design.md), [final record](jobs-v2.json), [Budget fit](budget.json), [Copies fit](copies.json) and [two sets of final weights](../../../../../models/glyph-stream/landmarks/).

## Exact addresses

| Questions | Count | Budget | Copies | Substitute | More | Full reader | Budget without question |
|---|---:|---:|---:|---:|---:|---:|---:|
| English XQuAD | 1,190 | 446 | 440 | 399 | 432 | 629 | 33 |
| Chinese XQuAD | 1,190 | 260 | 245 | 227 | 217 | 232 | 33 |
| English MLQA | 374 | 119 | 114 | 111 | 118 | 196 | 15 |
| Chinese MLQA | 529 | 43 | 37 | 44 | 36 | 49 | 9 |

Substitute uses Budget weights but supplies Copies features at inference. All methods retain the original glyphs at the selected positions. The 13 unreachable English XQuAD answers longer than 96 cells still count in the denominator. All four question sets have been used in earlier experiments.

On Chinese XQuAD, Budget gained 50 requests and lost 35 relative to Copies. Giving equal weight to the 48 articles, the difference was +1.46 percentage points (paired 95% interval +0.23 to +2.80). Against More the corresponding difference was +3.76 points (+2.38 to +5.17). The point estimate against the large reader was also positive, +2.55 points, but the interval ran from −0.20 to +5.31. On Chinese MLQA, with a single question per article, the difference against Copies was +1.13 (−0.38 to +2.65).

The advantage over Copies also remained uncertain in English, +0.40 points on XQuAD (−1.59 to +2.33). The deficit against the full reader was 15.59 points (11.83 to 19.29). Neither the [joint improvement rule nor the retention rule](evaluation.md) passed. The reader remains an option. We retain the ordinary model and distinguish these repeated tests from evidence on new sources.

The [frozen outputs](freeze.json) include intact and erased questions. The [independent audit](audit.json) verified 32,830 addresses and returned strips, 1,555,550,610 legal scores and 684 multi-window views. The [paired analysis](result.json) uses 10,000 bootstrap draws per collection and language.

## Single-request cost

The same 64 requests each received a warm-up and five more passes. The table gives the median total time for a measured pass divided by 64, from prepared glyph streams to selected output glyphs and a protected address. The [CPU](cpu/result.json) and [GPU](cuda/result.json) measurements alternate the order of the five PyTorch readers. One pinned CPU core was available to either implementation.

| Reader | Trained parameters | CPU, ms | RTX 4090 D, ms |
| --- | ---: | ---: | ---: |
| Full | 40,566,178 | 538.76 | 16.40 |
| More | 381,666 | 6.95 | 4.48 |
| Copies | 392,226 | 8.36 | 6.54 |
| Budget | 392,226 | 9.13 | 6.42 |
| Substitute | 392,226 | 8.37 | 6.34 |

The separately timed [C++ version of Budget](portable/) took 3.84 ms on the same requests, with agreement on the returned pictures and addresses. Its speed relative to the full reader includes the change of implementation. None of these timings includes text shaping, image segmentation, initial kernel compilation, response encoding for display or an extra call to the free writer.
