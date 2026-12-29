# Committing to a copy length

The [native writer](../reading-on/) can keep copying from a position that supported its last mark. Here the writer commits probability to complete runs of 1–32 marks at each boundary. It can draw a new glyph, stop or enter another run only when it reaches a boundary. We sum all explanations of the visible prefix before choosing the next picture.

The continuation rule outperformed the length choice on these questions. Forcing the trained length model to take only one mark at a time at inference erased every first-reference success.

| Stopped first-reference matches | Earlier 571 | Additional 512 |
|---|---:|---:|
| First sentence | 66 | 0 |
| Jump | 46 | 4 |
| Follow | 55 | 3 |
| Length | 22 | 2 |
| Length, single marks only | 0 | 0 |
| Length, exchanged question | 11 | 0 |
| Length, exchanged passage | 0 | 0 |

The paired difference from Follow is −5.78 points (95% interval −8.06 to −3.50) and −0.20 points (−0.59 to 0). Against the single-mark intervention the differences are +3.85 points (+2.28 to +5.60) and +0.39 points (0 to +0.98). Both planned criteria fail. The writer stopped naturally on 504 and 459 questions. Counting any retained reference gives 24 and three successes. All 24 first-reference successes across both panels were new as complete training answers. Two required drawing a mark outside both inputs. This is a repeated development comparison using the [same sources, limitations and research access](../reading-on/).

## When a future mark is already determined

If more than half the filtered mass must still emit the same visible run, later scoring cannot change those next greedy choices until the common run ends. The [check](proof.json) concerns forced choices, including pooled hidden origins. It gives no guarantee that a forced word answers the question. Forced marks accounted for 22,126 of 28,352 earlier positions and 16,301 of 26,622 additional positions. The longest guarantees were 23 and 22 marks. These are opportunities to skip decisions. Every position was still evaluated.

The [fit](length.json) has 102,252,106 parameters, including the fixed reader. It adds 12,320 over Follow. It took 219.7 seconds on one RTX 4090 D. The board counter advanced 65.5 kJ. All 18,411 old and new outputs and 48 paired intervals were checked again.

[Plan](protocol.md) · [Preflight](preflight.json) · [Generation](write.json) · [Sealed pictures](seal.json) · [Scores](result.json) · [Recount](recount.json) · [Implementation](../../../research/reading_length/)
