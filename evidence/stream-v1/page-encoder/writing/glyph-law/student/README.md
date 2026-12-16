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
