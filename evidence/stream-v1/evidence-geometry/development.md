# Removing blocks costs more answers than visual prediction restores

[Plan](protocol.md) · [Training](students.md) · [Frozen replies](development-freeze.json) · [Paired scores](development.json) · [Decision](selection.json)

The twelve-layer reader found both answers on 186 of 385 articles in a sans-serif font and 198 in a serif font. The earlier six-layer reader found both on 152 and 149. The four-layer readers fell below either. Predicting contextual evidence alongside the answer did not recover the missing answers in this comparison.

Each column gives a count. Locations refer to exact selected positions on the image and spellings to the accompanying text. The last column of each print gives articles on which **both** questions were located correctly. The separate generator supplies text. It was never asked to locate a rectangle.

| Method | Sans location /770 | Spelling /770 | Both /385 | Serif location /770 | Spelling /770 | Both /385 |
|---|---:|---:|---:|---:|---:|---:|
| Deep | 504 | 472 | 186 | 530 | 525 | 198 |
| Bound | 457 | 426 | 152 | 456 | 450 | 149 |
| Posterior | 425 | 395 | 131 | 419 | 417 | 126 |
| Forecast | 428 | 397 | 132 | 423 | 421 | 125 |
| Shifted | 430 | 398 | 132 | 425 | 423 | 126 |
| Qwen3-VL-2B-Instruct | — | 298 | — | — | 291 | — |

## Did the predictive loss help?

The test compares Forecast with ordinary distillation and with the same predictive term trained on mismatched features. Differences in the fraction of articles with both locations correct use equal weight for each of four collections. The table shows percentage points with paired 95% intervals over whole articles.

| Print | Subtracted method | Difference | Interval |
|---|---|---:|---:|
| sans | posterior | 0.09 | -0.63 to 0.78 |
| sans | shifted | 0.00 | -0.78 to 0.78 |
| serif | posterior | -0.17 | -0.67 to 0.26 |
| serif | shifted | -1.25 | -4.01 to 0.39 |

None of the four lower limits exceeds zero. The result concerns a supervised loss on pairs of endpoint representations. It does not settle the value of learning visual representations without answer labels.

By the [original rule](protocol.md), Posterior represents the short readers on the next documents. Its lower confidence limits against Bound for individual locations were −11.07 and −9.54 percentage points, below the −3 point allowance on both prints. The earlier **Bound** reader therefore supplies the independent cost comparison. The larger Deep reader also falls outside the parameter budget.

Chinese reviews remain difficult. Deep spelled 9 and 8 of 40 answers on these prints. The strongest location totals across all articles cannot substitute for this result. The 385 articles serve as development data. Different initialization, depth and language weighting confound comparisons with the earlier Bound reader. The three short readers form the controlled loss comparison.
