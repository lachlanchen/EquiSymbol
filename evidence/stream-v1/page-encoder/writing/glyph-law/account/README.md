# Six training runs on the same visual decisions

Each of six writers took 45,147 optimizer steps. The active positions and picture exposures agree down to the logged update blocks. [Three initial continuations](base.json) used one order. [The three forecast conditions](future.json) started from the terminal Shared weights and used a different permutation of the same batches. All six reached their planned endpoint in one session each.

| Training condition | Tensors | Learned scalars during these steps | Seconds | Peak allocated GiB | Board MJ | Decisions/s |
|:---|---:|---:|---:|---:|---:|---:|
| Repeat | 179 | 54,752,710 | 4833.4 | 6.90 | 1.426 | 131,199 |
| Dense | 176 | 64,148,422 | 5829.8 | 7.72 | 1.724 | 108,775 |
| Shared | 180 | 54,683,238 | 5084.4 | 6.89 | 1.497 | 124,720 |
| Detached | 185 | 54,979,302 | 6509.3 | 7.12 | 1.924 | 97,419 |
| Displaced | 185 | 54,979,302 | 6530.0 | 7.13 | 1.930 | 97,110 |
| Ahead | 185 | 54,979,302 | 6543.3 | 7.12 | 1.933 | 96,913 |

The six sessions used 9.81 device hours and 10.435 MJ, or 2.899 kWh, on one RTX 4090 D. This includes other activity on the board in the measured intervals. It excludes the host, earlier pretraining, engineering work and evaluation. The frozen teacher and common camera do not contribute to the optimizer counts. The three forecast fits discard 296,064 parameters at inference. Repeated examples count each time they appear.

## What the schedule contains

For each run we counted 8,396,580 request presentations, including 129,440 illustrated ones. Each had one supervised stopping decision. There were 564,935,430 drawing actions, 58,741,948 returns from the visible source, 1,029,273 lookups and 1,029,273 field actions. With stops these give **634,132,504 supervised decisions**, excluding 80,294,816 ignored positions. One action may return several visible characters.

Of these positions, 577,204,136 had eight further actions on the same answer. The temporal displacement could change 576,098,322 target addresses. The smaller number excludes replies with a single eligible forecast. A changed address need not imply a changed direction.

## Independent checks

The [recount](../../../../../../research/glyph_law/audit_fit.py) reconstructed counts from the stored training data. It reproduced the shuffles from their seeds and compared them with the receipts, including the terminal weight files, optimizer tensor sizes, update counters, rates and finite moments. The first CPU check took 85.6 seconds and the second reused the authenticated count array. The largest peak was 6.38 GiB, with no swap. No weights changed. This [audit](protocol.md) can identify inconsistencies in the saved material. It cannot independently replay every intermediate weight update.

[Primary translation comparison](../translation.md) · [Forecast comparison](../future/translation.md) · [Prediction direction](../future/direction/)
