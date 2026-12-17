# Drawing order in the visual writer

[Design](protocol.md) · [Training corpus](course.json) · [Admission results](trial.json) · [Representation geometry](theory.md)

## Predicting drawings before writing

The writer receives the question and the page in one stream. At the first step, six training queries predict which drawings will occur in the reply. Plan uses one local orthogonal vector per distinct source picture. Optical uses unit vectors from the encoder. Bag asks every slot to predict the mean of all requested drawing vectors, retaining multiplicities. Rehearse simply continues the original visible loss. Each starts from the same 1,516,966-parameter writer. All 74,304 parameters in the prediction head are removed after training. This is a supervised adaptation of the idea of [predicting hidden representations](https://arxiv.org/abs/2301.08243).

Each continuation takes 26,976 optimizer steps over 129,440 requests presented eight times, including 8,218,648 actions. The three predictive fits each supervise 1,227,664 drawing occurrences. Training time and energy are additional to [the original fit](../glyph-composition/combined.json). Each row uses one RTX 4090 D. Energy measures the entire board over the fit, excluding the host.

| Training record | Seconds | Board kJ | Peak allocated MiB | Writer bytes |
|:--|--:|--:|--:|--:|
| [Rehearse](rehearse.json) | 441.7 | 69.5 | 909.2 | 6,077,248 |
| [Plan](plan.json) | 428.1 | 69.6 | 910.7 | 6,077,248 |
| [Optical](optical.json) | 423.7 | 69.4 | 917.0 | 6,077,248 |
| [Bag](bag.json) | 432.5 | 70.5 | 910.7 | 6,077,248 |

The checkpoint size excludes the separate camera, projection, page selector and dictionary. The [earlier inventory](../glyph-composition/) counted 2,566,486 learned entries with those components. No parameter or timing claim about free dialogue follows from the size of this writer.
