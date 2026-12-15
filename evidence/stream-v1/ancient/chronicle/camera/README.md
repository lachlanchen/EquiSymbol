# Neighbours for a sign with no transcription

A pasted glyph need not match a printed heading. We tested three ways to suggest a page using only images, then measured the consequences of using a fixed acceptance rule. The [study design](design.md) fixes the observations and decision criteria. The [source census](collection.md), [thresholds](thresholds.json), [sealed predictions](freeze.json) and [score](result.json) document each step.

The gallery has 5,362 pictures under 1,628 headings. Titles, aliases and historical pictures of a page share a key. The first control uses the central image descriptor. The larger and smaller networks have 908,352 and 8,004 learned weights. A correct top suggestion is useful to a reader even when a cautious threshold declines the entry.

| Query | Count | Central | Large network | Small network |
|---|---:|---:|---:|---:|
| Same printed title | 256 | 256 / 252 | 256 / 254 | 256 / 245 |
| Second print face | 256 | 218 / 115 | 256 / 253 | 255 / 211 |
| Simulated camera, title | 256 | 143 / 26 | 255 / 203 | 253 / 27 |
| Original drawing | 256 | 256 / 256 | 256 / 251 | 256 / 251 |
| Simulated camera, drawing | 256 | 244 / 204 | 256 / 247 | 256 / 213 |
| Different collection, near matches excluded | 2,765 | 1,067 / 719 | 1,871 / 1,107 | 1,671 / 655 |

Cells give **correct first suggestions / correctly accepted pages**, each out of all queries. On the last row the small network found the right page in its first five suggestions 1,944 times. It served nine incorrect entries. The larger model served 20 incorrect entries. Giving each of the 1,351 families equal weight, the fractions correctly accepted were 28.1%, 43.8% and 26.3% respectively. With the heading absent from the directory (512 families, two queries each), the three methods served at least one incorrect entry on 10, 10 and 5 families.

**No method qualified to assign a page automatically.** The near-perfect first rank on printed titles was a poor predictor of coverage at the registered threshold. In the [atlas](../reader/) the original input remains in the glyph stream. The reader can examine a proposed match without silently renaming the shape.

The small network took 7.17 seconds to form a 2,745,344-byte FP32 index on a single CPU core. The larger one took 60.82 seconds for the same number of dimensions. Warm median single-query times were 1.88 and 8.28 ms. The [6,096 observations](sources.json) include three close comparisons separated from the cross-collection analysis. These results concern retrieval from this finite catalogue. No transcription or interpretation of the early inscriptions was graded.
