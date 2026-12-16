# How much language survives a tenfold reduction in weights?

Both small writers use 5,476,147 learned scalars including the camera and the optional interpreter. Shared uses 56,051,707. The smaller models inherited the same drawing head. Guided also learned from Shared's probabilities and visual states at training time. Solo learned from the task labels alone. At inference both wrote their own glyphs.

We kept the two directions of a sentence together for uncertainty estimates. Scores are chrF₂ on a 0 to 1 scale. An unfinished or invalid reply scores zero. The mean weights both directions and both collections equally.

| Writer | First 2,048 translations | Valid stops | Further 448 translations | Valid stops |
|---|---:|---:|---:|---:|
| Address | 0.2458 | 1,827 | 0.2530 | 405 |
| Shared | 0.3047 | 1,907 | 0.3149 | 416 |
| Solo | 0.0914 | 1,540 | 0.0947 | 348 |
| Guided | 0.1015 | 1,555 | 0.1011 | 350 |
| Text assistant | 0.3996 | 2,039 | — | — |

Guidance added 0.0101 on the [first sample](translations/result.json) with a paired 95% interval of 0.0061 to 0.0141. On the [second sample](additional/result.json), the gain of 0.0064 had an interval of −0.0031 to 0.0161. The stop requirement failed. Guided finished 578 of 1,024 English replies and 977 of 1,024 Chinese replies on the first sample. Completion alone cannot explain the gap. On the additional Chinese OPUS translations Guided finished 109 of 112 but scored 0.082 against 0.283 for Shared.

The [protocol](protocol.md) defines the thresholds, the [training comparison](transfer.json) checks the probability calculation and the [rare drawing test](rare-probe.md) examines the tails of that calculation. All scores use the terminal [Solo](solo/fit.json) and [Guided](guided/fit.json) weights. Training cost includes running Shared on Guided's examples. Creating Shared, the eye and the original data has a separate cost.


## What survived the smaller network?

The [15,280 requests per writer](retention/result.json) include paired controls and repeated questions. Each cell below counts successes under the original criterion for the task.

| Task | Requests | Shared | Solo | Guided |
|---|---:|---:|---:|---:|
| Arithmetic in English | 640 | 251 | 0 | 0 |
| Arithmetic in Chinese | 640 | 45 | 0 | 0 |
| XQuAD in English | 1,190 | 756 | 520 | 551 |
| XQuAD in Chinese | 1,190 | 346 | 145 | 192 |
| MLQA in English | 512 | 311 | 195 | 199 |
| MLQA in Chinese | 512 | 91 | 34 | 39 |
| Illustrated entry with the page supplied | 1,024 | 567 | 422 | 477 |
| Illustrated entry with autonomous lookup | 1,024 | 3 | 0 | 83 |

Guided gained 80 complete illustrated replies over Shared when each had to look up the page. With the page supplied it lost 90. A low success rate in the first condition can reflect the search, the writing, or both. On arithmetic both smaller models lost every exact answer. Each met six of the 28 requirements across 14 measures and two larger references. Neither qualifies to replace the larger model.

## Work and storage

A 10.24-fold reduction in learned scalars reduced file size with spelling from 255.46 MB to 53.15 MB. The drawing and reading assets do not shrink in proportion to learned weights. On one RTX 4090 D, Shared took 60.77 seconds for all 2,048 initial translations, Solo took 64.60 seconds and Guided took 66.18 seconds including startup. On the retention tasks Guided took 238.32 seconds against 259.95 for Shared. This includes the cost of generating differing lengths up to the original caps.

The [decision and resource record](decision.json) separates the last teacher fit from the two student fits. Solo and Guided each trained on 34,164,584 presentations. Their measured fits took 2.16 and 3.67 hours and 1.72 and 3.77 MJ of board energy respectively. A board counter includes concurrent activity and excludes the rest of the computer. Run-level totals describe these fits, with no claim of a hardware-independent speed or energy advantage.

The [shared context study](../../../../context-writing/protocol.md) tests whether the pen can use the reader's page representation. The [folded writer](../../../../folded-writing/protocol.md) reallocates the page weights to recurrent generation. Both require fresh measurements.
