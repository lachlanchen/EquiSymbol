# Learning when to keep reading

On 571 previously studied Chinese web questions the continuation writer returned 55 exact first answers. Its strongest untrained comparison, the first sentence, returned 66. On 512 further questions the writer returned three. The reader can carry a sequence forward from several possible locations and can draw marks that do not appear on either input. Neither capability established reliable answering.

## Experiment

The [plan](protocol.md) fixes the schedules, the source exchange and the stopping rule. [DuReader](https://aclanthology.org/W18-2605/) supplies the evaluation documents and questions. The earlier panel includes deliberately selected cases. The additional panel did not require the target to appear on the page. Both draw on official development data. Prior use of the same material outside this comparison is possible. Only the first target defines primary success. A cap fails, even when a visible prefix matches.

We kept 218,786 training records after the length and physical overlap checks in the [roster](roster.json). These include 190,671 broad DuReader lessons, 2,561 smaller DuReader lessons and 25,554 interval lessons. Each pass has 236,713 presentations with the registered repetitions. A fixed 85,836,590-parameter visual reader supplies context for the three fits. In two passes each writer received 18,604,136 decisions in 9,864 updates. Each fit took 218–219 seconds on one RTX 4090 D. The whole-board counters advanced about 65 kJ per fit. The counters include other board activity.

| Method | Earlier exact | Any reference | Mean best edit similarity | Further exact | Any reference | Mean best edit similarity |
|---|---:|---:|---:|---:|---:|---:|
| First sentence | 66 | 68 | .418 | 0 | 2 | .159 |
| Transfer quotation | 2 | 2 | .219 | 2 | 2 | .094 |
| [Jump](jump.json) | 46 | 49 | .440 | 4 | 10 | .204 |
| [Follow](follow.json) | 55 | 59 | .434 | 3 | 8 | .191 |
| [Fold](fold.json) | 54 | 58 | .425 | 2 | 6 | .186 |
| Follow, different passage | 0 | 0 | .122 | 0 | 1 | .106 |
| Follow, different question | 32 | 34 | .262 | 1 | 5 | .130 |

The [answer freeze](seal.json) precedes the [scoring](result.json). The [recount](recount.json) checks the marks and all 120 paired intervals over 11,913 responses. The primary Follow contrast against the lead was −1.93 percentage points on the earlier questions (paired 95% interval −4.20 to +0.35) and +0.59 points on the additional questions (0 to +1.37). Against Jump it was +1.58 points (−0.18 to +3.50) and −0.20 (−0.98 to +0.59). The planned advantage failed. The unchanged question matters less than the unchanged passage on the earlier set. All 55 earlier Follow successes were available as continuous copies. The three later successes required shapes absent from the inputs. The [source analysis](../reading-scope/) measures how often a different passage could help.

## What the smaller head buys

The factorization reduces the trainable projection and site biases from 4,235,000 to 334,400 parameters (12.66×). The full reader and writer fall from 102,239,786 to 98,339,186 parameters (3.82%). These are parameter counts. The optical basis, software, states and memory also take space. Earlier Fold minus Follow edit similarity has a lower limit of −.0255, outside the specified −.02 margin. Keep the original drawing head. This study establishes neither equal quality nor a comparable reduction in the whole model.

[Implementation](../../../equisymbol/reading_on/) · [Training and independent checks](../../../research/reading_on/) · [Preflight](preflight.json) · [Production timing](write.json)

Benchmark pages, answers and learned states remain local for noncommercial research. The reader is experimental. Check each answer against its source.
