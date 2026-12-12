# Which text reaches the optimizer?

The [pretraining plan](../corpus-plan.md) draws 11,811,160,064 next-token targets from 9,258,002 retained records. Counting each position once gives 5,972,873,349 tokens. The table counts the positions in the fixed schedule, including repeats. Completed updates appear in the training curve.

| Collection | Records | Token positions | Scheduled targets | Mean exposures |
| --- | ---: | ---: | ---: | ---: |
| Reference library | 1,029,608 | 30,065,305 | 220,019,712 | 7.32 |
| Early books | 65,389 | 13,245,135 | 78,345,216 | 5.92 |
| MiniMind | 1,247,273 | 419,009,949 | 787,822,592 | 1.88 |
| Wikipedia, English | 310,422 | 306,070,603 | 624,917,504 | 2.04 |
| Wikipedia, Chinese | 1,333,111 | 962,043,765 | 1,707,032,576 | 1.77 |
| Cosmopedia | 346,118 | 294,448,017 | 722,141,184 | 2.45 |
| Chinese educational text | 226,828 | 659,371,402 | 1,428,710,400 | 2.17 |
| FineWeb-Edu | 805,776 | 974,742,599 | 1,960,499,200 | 2.01 |
| TinyStories | 2,714,059 | 613,249,775 | 764,548,096 | 1.25 |
| FineMath | 296,375 | 494,447,577 | 828,953,600 | 1.68 |
| Additional English Wikipedia | 310,886 | 255,280,035 | 542,597,120 | 2.13 |
| Additional Chinese educational text | 227,009 | 657,441,688 | 1,425,282,048 | 2.17 |
| Additional Cosmopedia textbooks | 345,148 | 293,457,499 | 720,290,816 | 2.45 |

The [reference library](../library-plan.md) includes 19,093 book records and material on character history, roots, affixes and word origins. Its [independent count](../documents/library-check.json) covers the boundaries and text of every retained training document. Some scans have machine transcriptions. Parts of the educational and story collections are synthetic. The original books and case-level records remain private.

After the [benchmark screen](../data-split.md) and per-source filters, a second pass compared a 128-bit digest of each complete token sequence across collections. It dropped another 1,035 training duplicates and found no additional complete matches to the 31,595 development and test records. Shorter overlaps and paraphrases can remain.

The [schedule](mixture.json) specifies all 11,534,336 windows in two mixtures. Each window predicts 1,024 positions. At the end of a collection it wraps back to the beginning. Within the first mixture, the gap between successive starting positions in a sorted circular traversal is at most 1,024 in every collection. Thus every retained token is predicted at least once. The [replay](coverage.json) rebuilt a second view of the filtered streams and checked 2,831,050 input and target tokens, including the boundaries where duplicates had been cut. It recounted all 5.97 billion positions. The 4,096 full-width symbols account for 88.35% of them.

The [code](../../../research/stream_mixture.py) verifies both the original [shards](../corpus-sources.json) and the [supplement](../extra-sources.json). On a machine with the verified source partitions, use `python -m research.stream_mixture` once and `python -m research.check_stream_mixture` for the independent traversal. The first command refuses to overwrite a completed schedule.

## Further training at fixed size

After 90,112 updates and 11,811,160,064 target tokens, the [two-card fit](result.json) finished in 47,632 s at 247,966 targets/s. The two RTX 4090 D board counters advanced by 7.82 kWh together. The measurement includes other activity on both boards and omits the rest of the workstation. Peak allocated memory reported by the training processes was 8.57 and 8.25 GB.

The [CPU replay](replay.json) independently scored the exported 79,524,480-parameter model at steps 57,344 and 90,112 on the same 386 validation windows. Each export contains 6,758,400 embedding and readout parameters. Equal weighting of the 13 sources reduced loss from 2.3060 to 2.1867 nats per token. The paired saving was 0.1193 [0.1152, 0.1235] nats. Loss fell in 385 windows. The largest absolute deviation of a source mean from the training evaluation was 0.00089 nats after rounding up.

| Positions in the replay | Count | Loss at 57,344 | Loss at 90,112 | Top one at 57,344 | Top one at 90,112 |
|---|---:|---:|---:|---:|---:|
| All, equal position weights | 395,264 | 2.1510 | 2.0463 | 55.07% | 56.73% |
| Full-width entries | 342,184 | 1.9084 | 1.8191 | 57.87% | 59.39% |
| Lower-rank entries | 53,080 | 3.7150 | 3.5104 | 37.04% | 39.55% |

The two earliest-book windows carry the same combined weight as the 32 windows in each larger source under the first calculation. The [paired intervals](replay.md) describe windows used in model development. Documents may recur. Both checkpoints use the same rank allocation, so the comparison estimates the change with further training. Free generation requires a separate test. The single-core replay took 3,351 s with 3.53 GB peak memory and zero swap.
