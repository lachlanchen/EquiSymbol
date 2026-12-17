# Preserving the reading while reducing GPU launches

[Protocol](protocol.md) · [What a mean embedding loses](theory.md) · [Full measurements](training.json) · [Independent recount](verification.json)

The compiled path preserved all 64 replies and saved 10.33% of total time on PNGs and 7.65% on reduced JPEGs. The required saving was 10% on each printing. **The existing page reader remains the default.** The timing study ended on training inputs. There is no held comparison or new language score.

The [Interaction reader](../reading-confirmation/) saw the first 32 training passages with one question each, once per printing. Both implementations used the same frozen weights on the same RTX 4090 D. We measured each request separately from encoded bytes and question through extraction, spelling and synchronization, alternating the order of the two implementations across five passes after warm-up. Each cell summarizes 160 calls. Total time includes requests that used the original implementation.

| Printing | Implementation | Total ms | Median ms | 95th percentile ms |
|---|---|---:|---:|---:|
| Clean PNG | Original | 854.18 | 4.78 | 7.39 |
| Clean PNG | Compiled | 765.98 | 4.22 | 7.55 |
| Reduced JPEG | Original | 1,000.89 | 5.88 | 8.87 |
| Reduced JPEG | Compiled | 924.27 | 5.39 | 8.20 |

The [device program](../../../equisymbol/reading_program.py) keeps the probabilities of the readings relevant to the question as well as the mean visual embedding. It preserves the full alphabet for the normalization. A second program chooses an interval. Every box, camera decision, confidence, selected image, proposed reading, score and spelling agreed. The measured differences in the projected means and expected runs were zero. Both versions repeated their respective decisions on all five passes. Equality preserves incorrect answers too.

Of 448 compiled-reader calls including preliminary checks, 308 used the staged camera calculation. Questions with an unlisted shape accounted for 84 calls and length limits for 56. The bypasses belong in the totals. The experiment cannot isolate their contribution to the JPEG result.

Restoring the original reader took 7.42 s. Adding the second implementation cost 0.158 s at construction and 101,580,800 more allocated device bytes with both resident. The full job including loading, compilation, checks, warm-up and both timings took 60.28 s through the recorded measurement and 1,722 J on the board. This joint counter does not measure either implementation's energy in isolation.

[Measurement code](../../../research/reading_program/benchmark.py) · [Recount from the private per-call ledger](../../../research/reading_program/recount.py)
