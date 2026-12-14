# What the next action sees

A [fixed panel of 34 requests](protocol.md) includes both questions about a pair of original book images and a second pair in which their roles are reversed. In the public interface an answer prefix consists of unnamed pictures, their event widths and structural boundaries. A photograph can have no character code. Disabling all letter and word lookups still gave the original first transfer reply. We exported the response as an HTML image sheet, restarted the program and continued from its first pictured action. The suffix, complete picture-only output, optional reading and stop all passed the [recorded checks](result.json).

In a reply we selected the first drawing and the first lifted strip that preceded another action. We replaced that mark with paper of equal width, kept the same prompt and boundaries, and recomputed the next action. The next output event, including the actual pixels of any drawing, changed at all 12 drawing probes and 8 of 30 lifted-strip probes. The distribution over the five actions changed at all 42 probes. The action type or the selected interval changed at six lift probes and no drawing probe. These observations establish that visible ink affects the continuation. They cannot show that the changes improved the answer.

**A limitation of the feedback.** The writer measures a strip by its first image, mean image, last image and width. All permutations of the interior have the same summary because summation is commutative and the integer pixel sums fit exactly in float32. Reversing the interior changed the actual strip in all 44 tests while leaving every summary and every next decision unchanged. This invariance applies to a strip in a reply. The source page has its own order-sensitive encoder.

## Numerical repeatability

| Compared with single-request CPU inference | Action, address and stop | Identical delivered pictures | Largest shade difference out of 255 |
|---|---:|---:|---:|
| Original GPU batch | 34/34 | 28/34 | 2 |
| CPU with full-prefix recomputation | 34/34 | 33/34 | 1 |
| CPU with exhaustive interval search | 34/34 | 34/34 | 0 |
| CPU with cached source measurements | 34/34 | 32/34 | 1 |

Full-prefix and incremental decoding on a common sequence of images agreed on all 564 action and address decisions. Three proposed outputs differed in actual ink. The largest logit difference was 0.00001526, with a maximum total variation of 0.000000385 for the action probabilities. The [short search](../../../../../radial/stream_visible_steps.py) examined 268 of 74,129 possible first addresses in 67 lifts. Every unexamined bound lay strictly below the winning joint score.

The byte-for-byte requirement failed. Preserve the original GPU answers, including all misses. Loading the native writer took 0.57 s. The 34 single-request CPU calls together took 54.17 s, a mix of endpoints and capped replies. The audit including all other comparisons and fresh commands ran for 392.60 s on one CPU core with zero swap. See the [probe ledger](probes.jsonl.gz) and [implementation](../../../../../research/replay_stream_written_state.py).
