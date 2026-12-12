# The cost of a symbol

The strongest of the nine matched designs shares the input and output weights. Across two runs it uses 12.03 million parameters and predicts 44.21% of the test symbols correctly. Separate matrices use 14.49 million parameters and predict 43.36%. The tied version saves 16.97% across the complete network.

Each row averages two random initializations. Both have 6,144 updates on 50,331,648 targets per run. The shared eight-block trunk has 9,570,048 trainable scalars. Within a seed the trunk, block order and learning schedule are identical. The [plan](../symbol-plan.md) fixes the endpoint and the 0.03-nat development tolerance. Loss is in natural log units per next symbol, lower is better. Rate is thousands of training targets per second on one RTX 4090. Memory is the highest allocated GPU memory in decimal GB.

| Vocabulary design | Trainable | Dev | Test | Top one | Rate | GB |
|---|---:|---:|---:|---:|---:|---:|
| Two full matrices | 14,485,248 | 3.032 | 2.898 | 43.36% | 609 | 2.15 |
| Shared full matrix | 12,027,648 | 3.004 | 2.872 | 44.21% | 615 | 2.13 |
| Full input, conditional output | 12,307,712 | 3.464 | 3.360 | 38.58% | 620 | 1.68 |
| Shared rank 96 | 10,221,312 | 3.229 | 3.100 | 42.23% | 625 | 2.10 |
| Shared rank 96, conditional | 10,284,288 | 3.274 | 3.148 | 41.29% | 619 | 1.80 |
| Shared rank 96, conditional + ink | 10,333,440 | 3.258 | 3.132 | 41.50% | 618 | 1.80 |
| Shared rank 96, conditional + shuffled ink | 10,333,440 | 3.278 | 3.155 | 41.21% | 614 | 1.80 |
| Shared rank 96 + ink | 10,270,464 | 3.222 | 3.097 | 42.39% | 616 | 2.11 |
| Shared rank 96 + shuffled ink | 10,270,464 | 3.223 | 3.096 | 42.32% | 610 | 2.11 |

### What the visual signal changes

Keeping the real symbol-to-ink mapping improves the conditional model over a fixed permutation in both runs. Its smaller matrix still costs 0.261 and 0.247 additional development nats over full sharing. The flat low-rank model shows no consistent mapping advantage. None of the smaller variants reaches the tolerance against full sharing. The two-stage output can reduce activation memory, which matters when scoring many locations on an image. These text comparisons leave that application open.

The historical MiniMind B evaluation has one document spanning the development and test boundary. Removing the first six 256-position test contexts leaves 63,999 positions. The table below shows second-model loss subtracted from first-model loss. Intervals resample 250 nonoverlapping context blocks 10,000 times with the two seeds held fixed. A document may cover several blocks. These descriptive intervals do not quantify between-training variation or performance on new domains.

| Paired loss difference after exclusion | Nats | 95% interval |
|---|---:|---:|
| Shared vs separate full matrices | −0.0218 | [−0.0331, −0.0114] |
| Conditional full input vs shared full matrix | +0.4808 | [+0.4530, +0.5100] |
| Conditional real vs shuffled ink | −0.0229 | [−0.0280, −0.0176] |
| Flat rank 96 real vs shuffled ink | +0.0021 | [−0.0032, +0.0073] |
| Conditional rank 96 with ink vs shared full matrix | +0.2590 | [+0.2501, +0.2679] |

The [training record](result.json) binds each final state, draw order and source. The [recount](recount.json) checks all summaries and compares 9,216 stored losses against full CPU distributions, with maximum absolute discrepancy 0.000037 nats. Reproduction uses [the trainer](../../../research/train_symbol_budget.py) and [the independent reduction](../../../research/recount_symbol_budget.py). The 905,969,664 target exposures include the matched repetitions across conditions. Only the existing 339,389,076-position training stream supplied data. The validation and test sets have been used in earlier studies.
