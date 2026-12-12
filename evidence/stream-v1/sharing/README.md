# A smaller symbol table at nearly unchanged language loss

A rank restriction on low-frequency symbols saved 2,285,568 of 19,274,112 trainable parameters (11.86%). Compressing the same number of randomly chosen rows missed the [criterion](../compression-plan.md) in both runs. Reusing two transformer layers missed in one. This is a test of parameter allocation on the [screened MiniMind corpus](../documents/minimind.json). It does not measure conversation quality.

The vocabulary has 16,384 addresses. Each full key is a vector of width 384. The selected model uses full keys for 16 controls and 4,080 frequent symbols. The remaining 12,288 keys share a learned projection from width 192. Every address still competes in the same softmax at every step. The input and output matrices are tied. This changes the number of learned readout parameters. The learned keys may have unequal pairwise distances. The separate [equidistant and optical comparison](../symbol/README.md) tests the coding ideas.

| Design | Parameters | Development loss | Test loss | Correct test tokens |
|---|---:|---:|---:|---:|
| Shared | 19,274,112 | 2.29493 / 2.29790 | 2.32661 / 2.32668 | 113,295 / 113,245 |
| Rare keys compressed | 16,988,544 | 2.30235 / 2.30300 | 2.32664 / 2.32884 | 113,065 / 113,299 |
| Random keys compressed | 16,988,544 | 2.33554 / 2.33861 | 2.36135 / 2.36849 | 112,627 / 112,678 |
| Repeated layers | 16,028,544 | 2.32048 / 2.34062 | 2.34707 / 2.36997 | 112,718 / 112,121 |

Entries give seed 8128 followed by 6773. The unit of loss is nats per token. Each training run used 33,554,432 targets with the same 256-symbol blocks within a seed. The score includes every complete development block (194,560 targets) and test block (212,736 targets). The [decision](selection.json) preceded test scoring. The two runs of the selected design increased loss by 0.000024 and 0.002155 nats on test. Resampling 650 target documents 10,000 times gives respective paired 95% intervals of [−0.00356, 0.00360] and [−0.00237, 0.00641]. Shared contexts can cross documents. These intervals describe variability in the fixed test records and hold the two trained models in each comparison fixed.

The smaller model reduced loss by 0.063 and 0.150 nats among the rare symbols themselves. Its loss on frequent symbols and controls rose by 0.0013 and 0.0052 nats. The projection can share evidence within a sparse vocabulary. This comparison cannot identify the mechanism or establish transfer to a larger network.

The [trainer](../../../research/train_stream_sharing.py) wrote the [learning curves, inputs and weight hashes](result.json). The [independent reduction](../../../research/verify_stream_sharing.py) checked all eight training orders, parameter counts, frequency masks, token losses, selections and both evaluation cohorts. A CPU restore of the first, middle and final full block under each condition checked 12,288 probabilities. Maximum loss discrepancy was 0.000016 nats. The [replay ledger](verified.json) gives the paired intervals and all frequency splits.
