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
