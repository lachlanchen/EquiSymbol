# Keep the original image arithmetic when teaching a glyph reader

We measured hidden vectors before the visual tower merged neighbouring tiles. In a dense document, two occurrences of the same character can have different neighbours. The experiment uses small changes in their vectors as supervision. Batch-dependent rounding could alter those changes.

The first batched measurement failed its comparison with the original model. It stopped on the first training group of eight 960-position documents, before writing a projected observation. The archived error log has SHA-256 `6d47e0b4e237fae7194790bd008eb4c70b181cc80de712bcb68ae9a5e912c82f`. The untouched sparse allocation is kept separately.

We [compared](precision.json) the first training page at each of the 13 raster sizes with the unmodified visual tower at the same precision. For each size the minimum is over all glyphs in that page, including padding, at blocks 12 and 18. The table takes the worst value across sizes. It does not measure the effect on language quality.

| Arithmetic | Minimum cosine with grouped evaluation | Maximum absolute discrepancy with one page |
| --- | ---: | ---: |
| bfloat16 | 0.472658 | 0 |
| float16 | 0.882576 | 0 |
| float32 | 0.99999976 | 0 |

An average could hide these differences. For example, even the lowest page and layer mean for bfloat16 was 0.99873. We retained the original bfloat16 tower and [recorded its single-page operations](../../../research/glyph_context/tower.py) in a CUDA graph. Each replay writes to a separate result before the next input. Only sign projection and transfer group the measurements. For each geometry the first and, where present, last page of the first group must match the original hidden states exactly. All tolerances from the first run remain in force.

The [comparison script](../../../research/glyph_context/precision.py) was run with the [original implementation](https://github.com/lachlanchen/EquiSymbol/blob/ed070b26982e3d87c1092a2bad7ada3943f6a661/research/glyph_context/tower.py). Its casts used the same loaded weights successively. The float32 condition in this diagnostic therefore tests arithmetic, and cannot recover precision absent from the original weights. No held-out source or task answer entered the comparison.
