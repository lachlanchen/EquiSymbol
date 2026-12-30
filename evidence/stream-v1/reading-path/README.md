# Where does the reader spend time?

[Plan](protocol.md) · [Separate timing plan](repetition.md) · [Measurement](recheck.json) · [Executed script](../../../research/reading_path/recheck.py) · [Full English comparison](../quick-reading/)

Reading the passage and the question from pixels took an average of 16.60 ms in the component measurements. Choosing and returning a reply took 8.00 ms. Even eliminating the cost of the language network alone would leave the optical path longer than the 4.8 ms target for the earlier 8B comparison.

The first 16 document positions in the [earlier picture comparison](../screen-energy/) supplied all four encounters apiece. Every request starts from the encoded page and the encoded question. We read each with the existing Indexed model. The clock starts after loading and warm-up. The same material served for three passes. The first measured the whole call. A second synchronized between parts. A third recorded individual function times. We rechecked all 192 calls against their original returns.

| Interval | Observations | Mean ms | Median ms |
|---|---:|---:|---:|
| Whole request | 64 | 29.864 | 24.077 |
| Page | 64 | 12.673 | 10.853 |
| Question | 64 | 3.922 | 3.749 |
| Answer selection | 64 | 5.591 | 5.019 |
| Return both packets | 64 | 2.405 | 2.076 |

The component rows concern completed calls. The whole-request row includes any unavailable answers. Each synchronization can disrupt overlap. Medians of the parts do not add up to a median end-to-end time. Cumulative function times in the [profile](recheck.json) include nested work, interpreter overhead and waits for the board.

The original test failed on the first request. It required bitwise equality even for probabilities. The failure log did not isolate which field differed. Across three earlier GPU passes, probabilities had changed on 701 of the 960 calls. In the separate profile, 87 of 192 checks agreed exactly on all fields. All 192 agreed on reply, both answer streams, positions and other recorded details. Maximum absolute probability drift was 1.31 × 10⁻⁹, within the earlier reader tolerance of 10⁻⁵. This preserves the original failure and does not prove that all GPU repetitions will agree.

The function profile assigns 1.256 s of 1.895 s to the two calls that read an image across 64 requests. Optical network calls account for part of that time. Decoding image bytes and finding the text region also contribute. A faster camera must include these costs in its comparison. These 64 observations are diagnostic and do not replace the full 768-request times.
