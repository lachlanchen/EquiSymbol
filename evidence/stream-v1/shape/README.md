# Can symbol shapes help a language learner?

Six matched fits used the same 79,524,480 deployed parameters. Their inputs and targets were ordinary text. At training time the **shape** model could share updates between symbols that resemble one another in two typefaces. A second model used exactly the same visual features assigned to the wrong symbols by a fixed within-group permutation. The third used only the trainable dictionary. A smaller loss is better.

| Seed | Training method | Development nats per token | Test nats per token | Training targets/s |
| ---: | --- | ---: | ---: | ---: |
| 157 | Plain | 2.829372 | 2.859023 | 236,384 |
| 157 | Shape | 2.815485 | 2.845836 | 236,767 |
| 157 | Permuted | 2.815849 | 2.844633 | 236,936 |
| 619 | Plain | 2.824249 | 2.852884 | 236,837 |
| 619 | Shape | 2.812129 | 2.841870 | 233,272 |
| 619 | Permuted | 2.824756 | 2.854315 | 236,589 |

Each score is the mean of the three collection means. Each run predicted 100,663,296 positions, using the same tokens in the same order within a seed. The [development decision](decision.json) selected the true shapes before scoring test. They beat both controls on both development runs and gained 0.013004 nats per token over plain. On test, the comparison with shuffled shapes changed sign between runs. Shape information is a possible source of the gain. The benefit of sharing updates even with permuted features means the total gain over plain can overestimate the contribution of visual similarity alone.

## Where the gain occurred

Test differences average the two paired seed differences at each position. Parentheses give 95% percentile intervals for 10,000 paired document resamples, conditional on those trained networks.

| Collection | Documents | Test targets | Shape minus plain | Shape minus permuted |
| --- | ---: | ---: | ---: | ---: |
| MiniMind | 649 | 211,968 | −0.01519 (−0.01769, −0.01271) | −0.00846 (−0.01086, −0.00616) |
| Chinese Wikipedia | 663 | 431,104 | −0.01277 (−0.01509, −0.01048) | −0.00170 (−0.00337, +0.00001) |
| English Wikipedia | 169 | 167,936 | −0.00834 (−0.01135, −0.00534) | −0.00670 (−0.00938, −0.00388) |

On every collection, the absolute difference from plain was larger for the 12,288 rare rows than for the 4,096 full-width rows. In English Wikipedia the gains were 0.01867 and 0.00498 nats respectively. In Chinese Wikipedia the **permuted** variants did slightly better on rare rows, by 0.00110 nats. These are descriptive subgroup comparisons. There are only two training seeds.

Mean test loss over seeds and collections was 2.843853 with real shapes, 2.849474 with permuted shapes and 2.855954 with plain training. The [replay](check.json) reconstructed both training orders and verified the per-position losses, class strata and predicted hits. It also loaded all six exported states on CPU and recomputed 36,864 token costs, with maximum absolute error 0.000027 nats. The six-run job held two RTX 4090 D cards for 45 minutes 30 seconds including evaluations. Peak host memory was 6.9 GiB, with swap disabled. See the [plan](../shape-plan.md), [trainer](../../../research/train_stream_shape.py) and [recount](../../../research/check_stream_shape.py).

## Why this can help without adding inference weights

For each frequency group, let $E$ be the free symbol table, $S$ the fixed matrix of centered, projected, row-normalized images, and $A$ a zero-initialized matrix. The table supplied to the network is $K=E+\alpha SA$, with $\alpha=1/4$. The rare table is then expanded by its ordinary rank-320 projection. Of the 16,384 rows, 15,538 have visual features. Other rows have zero features. The [constructor](../../../research/stream_shape.py) averages two fonts and uses 128 principal coordinates.

If $G$ is the gradient with respect to $K$, the two parameter gradients are $G$ and $\alpha S^\top G$. One simultaneous gradient descent step of size $\eta$ gives

$$
 K' = K - \eta(I+\alpha^2SS^\top)G .
$$

Thus a symbol can share an update with visually similar neighbours, including when its direct gradient is small. The symmetric multiplier is positive definite since its quadratic form on a vector $v$ is $\|v\|^2+\alpha^2\|S^\top v\|^2$. This identity describes ordinary gradient descent. The actual optimizer, AdamW, separately normalizes the two gradients. For either optimizer, replacing $E$ with $K$ and discarding $S,A$ after training leaves the same table at the export precision.

The two maps use $128(640+320)=122,880$ extra trainable scalars in the fitting phase. The [training records](result.json) verify equality of dictionary entries and all 16,777,216 logits on a 1,024-position input before and after export for each run. The fixed features cost no storage in the exported language model. The shared rank constraint on infrequent symbols provides the [parameter reduction](../sharing/README.md). The [balanced external code](../equidistance.json) is a separate interface.
