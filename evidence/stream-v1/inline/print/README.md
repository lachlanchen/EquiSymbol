# Where a local print classifier helps and fails

On six previously unused illustrated books, the second classifier removed 136 spurious crops at the cost of two correct matches. **It still marked 13 of the 20 text-only paragraphs.** The [automatic routing criterion](plan.md) failed. The classifier remains an experimental component.

| Pixel input | Matches | Extra crops | F1 | Clean cuts | Complete positive layouts | Marked negatives |
|---|---:|---:|---:|---:|---:|---:|
| Six works, first detector | 42/52 | 269 | .231 | 33 | 3/20 | 18/20 |
| Six works, second classifier | 40/52 | 133 | .356 | 34 | 3/20 | 13/20 |
| Six works, boxes from another paragraph | 0/52 | 199 | 0 | 0 | 0/20 | 18/20 |
| Repeated Chinese standard layout | 48/56 | 1 | .914 | 47 | 38/45 | 0/45 |
| Repeated Chinese alternate face and width | 47/56 | 777 | .107 | 45 | 4/45 | 38/45 |
| Repeated Chinese binary layout | 39/56 | 101 | .398 | 37 | 13/45 | 27/45 |
| Repeated Chinese publisher pages | 78/93 | 1,168 | .117 | 47 | 0/71 | 56/71 |

The 95% interval for the fresh F1 gain was [.069, .236] against the first detector and [.163, .532] against exchanged coordinates. These are whole-book percentile intervals from six works. One book, *The Rosetta Stone*, contributed 30 of the 52 pictures. All pages were counted. The detector only saw pixels, with no access to the title or image elements. The tested English pages are [new layouts of genuine paragraphs and original artwork](sources.json). Prior language exposure to the underlying texts is possible. No inserted training raster matched this new set. A correct mark requires a one-to-one overlap of at least half the union. The clean-cut diagnostic requires ≥95% of target ink and ≤10% foreign ink. Complete layouts need all target matches in reading order without extras.

The [original Chinese failures](../README.md) motivated this trial. On that repeated standard layout, extra crops fell from 25 to one. The paired F1 gain was [.064, .248]. That gain did not transfer even to the alternate face and width of the same paragraphs. The .279 threshold was chosen using only the 30 original development layouts. On the first fresh paragraph (*Mesopotamian Archaeology*), the new detector recovered the wedge picture at its original bounds but also returned five spans of ordinary print. On long pages even a small error rate per letter makes a false alarm likely.

The verifier added 59,133 learned parameters to the 94,773-parameter detector. It trained for 4,096 updates on 24,576 generated patches in 505 seconds on one CPU core. The paired search, verification and carrier check took a median 76, 217 and 3 ms respectively on fresh pages. Every recorded candidate kept its original crop through the reversible glyph transport. This result concerns placement and pixel identity. It does not establish a reading of the symbols.

[Model](../../../../radial/stream_print.py) · [Training](../../../../research/train_stream_print.py) · [Fit](fit.json) · [Threshold](selection.json) · [Frozen outputs](freeze.json) · [Per-work results](result.json) · [Scoring](../../../../research/grade_stream_print.py)
