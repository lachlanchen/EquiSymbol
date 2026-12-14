# Continuous print changes what a character looks like

[Method](design.md) · [Weight record](fit.json) · [Independent reconstruction](confirmation.json) · [Language scores](result.json) · [Line joining](layout/)

We continued the same [three-digit visual reader](../) for 7,986 updates. It saw 19,655,310 labels on automatically cut images from printed lines and 25,158,095 earlier presentations. The sequences, degree of repetition and sampled views matched the [prototype reader's adaptation](../../crops/). Typesetting was simulated from the 13 text collections. The run took 121.58 seconds on one RTX 4090 D, with peak live allocation of 4.13 GB.

| Character reading | Covered / 1,737,993 | Whole pieces / 15,554 | Token edits / 631,825 |
|---|---:|---:|---:|
| Before | 1,717,785 | 6,141 | 45,038 |
| After | 1,732,077 | 13,107 | 12,587 |

Giving equal weight to 2,580 source families, the gain in exact sequences was **34.59 percentage points** (paired 95% interval 33.07 to 36.08). An aggregate tie can mask script-specific differences. The updated model correctly identified 1,517,675 ASCII positions against 1,514,970 for the initial four-table system, while it lost 2,098 basic Han positions (193,123 against 195,221). The adapted four-table reader still recovered more whole pieces, 13,938. Almost all covered cells can be right while many passages contain an error.

| Input | English before / 192 | After | Chinese before / 152 | After |
|---|---:|---:|---:|---:|
| Separated print | 90 | 92 | 31 | 34 |
| Other article | 1 | 1 | 0 | 0 |
| Question also printed | 87 | 92 | 27 | 35 |
| Clean cuts | 58 | 69 | 24 | 27 |
| Damaged cuts | 16 | 67 | 15 | 27 |

Each answer had to stop naturally and match a reference. Mean chrF2 on 128 translations per language changed from .5374 to .5436 in English and .2521 to .2531 in Chinese. The reader reduced edits on every tested page in both print qualities, but answered both questions on only 12/96 English articles in either quality. The larger reader did so on 17 clean and 20 damaged pages. This missed the prespecified threshold.

The controls differed at synthetic line boundaries. The compact reader predicted a character even for the separator. The larger system made a spacing decision there. The [next comparison](layout/) retains the complete scalar predictions and changes only the reading of layout positions, with a separate check of tokenization.
