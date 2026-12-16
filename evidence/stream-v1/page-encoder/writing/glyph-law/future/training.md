# What a prediction eight actions ahead costs

The writer can lift a phrase in one action or spend the same action drawing a single mark. We trained a predictor to estimate the **direction of the change in the writer's hidden state** over the next eight actions. The [protocol](protocol.md) fixes the comparisons and stop rules. In each fit a stationary copy of [Shared](../shared/fit.json) reads the clean reply, while the learner sees the usual corrupted feedback up to the current decision. A question, the pictures on its page and the past of the reply are visible to the learner. The teacher's future states enter only the training objective.

- Detached blocks the predictor's gradient at the learner. The writer still trains on all the same visual decisions.
- Displaced allows the gradient but rotates the targets by half the available positions within each reply. A single eligible target must stay put.
- Ahead lets each prediction train the writer at the intended position.

## Measured on one RTX 4090 D

Each fit restarted from the same weights with the same schedule of 45,147 updates. Each covered 8,396,580 training presentations, 634,132,504 decisions and 564,935,430 drawing targets. Exactly 577,204,136 positions had a real target eight decisions later. The last eight decisions in each reply, including the final stop where present, still received ordinary supervision.

| Continuation | Targets moved | Step time, s | Session time, s | Peak allocated GiB | Board MJ |
|---|---:|---:|---:|---:|---:|
| [Detached](detached/fit.json) | 0 | 6464.7 | 6509.3 | 7.12 | 1.924 |
| [Displaced](displaced/fit.json) | 576,098,322 | 6489.6 | 6530.0 | 7.13 | 1.930 |
| [Ahead](ahead/fit.json) | 0 | 6498.9 | 6543.3 | 7.12 | 1.933 |

Step time is summed over the logged update blocks. Session time also includes other work within the measured interval, including checkpoint writes. Energy is the change of a whole-board meter. It can include unrelated work on the card and omits the host. Each prediction head had 296,064 trainable weights. The frozen teacher and prediction head can both be discarded. The inference writer in every row still has 54,683,238 weights. That count excludes the optical front end, the bank of drawings and any reader used to transcribe them.

To assess language quality we compare the actual emitted pictures, their stopping decisions and the registered readings. A lower predictor loss alone is insufficient.
