# How quickly can the reader return the original strokes?

On 128 warm calls on one RTX 4090 D, the [Transfer reader](../united-reading/) with full-precision **Direct** execution took **0.928 seconds**. Plane, the earlier visual 8B writer on the same board, took 99.837 seconds. Both answered 75 questions correctly. The ratio was 107.64 (paired 95% interval 100.68 to 114.28). Pooling hides the difference between the books and the examinations.

| Same 128 pictures | Plane | Transfer | Time ratio | Passage interval |
| --- | ---: | ---: | ---: | ---: |
| Novels | 41/64 | 45/64 | 100.22 | 93.86–106.56 |
| Exams | 34/64 | 30/64 | 113.32 | 102.23–123.14 |

Our [criterion](protocol.md) required the lower endpoint to clear 100 in **each** collection, no loss of correct answers in either and a pass on the larger accuracy test. The novel timing, exam count and full accuracy requirement all failed. These measurements concern locating and issuing short excerpts on familiar sheets. The 8B system can also generate an answer outside the passage. They cannot establish a hundredfold improvement in general language, learning cost or energy.

## Where the time went

We tried three implementations in rotating order on each unmodified model. The primary comparison used Recheck. Direct was a separately specified test of how much the same-precision changes achieved. The table reports the middle of three complete 128-call passes for each path. J counts the whole board during that pass. The earlier Plane pass measured 14,604 J. None of these totals includes startup, host energy or training.

| Model | Path | Seconds | 95th percentile, ms | Board J | Time vs Concurrent, ratio and 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Whole | Concurrent | 1.256 | 14.22 | 241 | 1 |
| Whole | Direct | 1.027 | 12.08 | 214 | 1.22 (1.18–1.27) |
| Whole | Recheck | 1.098 | 9.51 | 209 | 1.14 (0.78–1.51) |
| Transfer | Concurrent | 1.177 | 14.55 | 234 | 1 |
| Transfer | Direct | 0.928 | 11.69 | 206 | 1.27 (1.22–1.32) |
| Transfer | Recheck | 0.948 | 9.32 | 194 | 1.24 (0.85–1.63) |

[Concurrent](../late-cuts/) cuts the page as the language network runs. Direct compiles the boundary searches, preserves tie order, finds the two best interval scores in linear time and emits both the answer PNG and the reusable EQG from the selected regions. It moves redundant verification of those two files outside the timed call. We included file production and device synchronization and retained no feature or answer cache between requests. Full-precision Direct saved time on both readers. The interval for Recheck included no speedup in both cases. Direct alone qualified for optional use.

Recheck reads in half precision first. When the top two addresses are too close, it reads again in full precision. A change shared by every score cannot change the winner. If the gap is strictly larger than the range of changes, no alternative can catch it. This follows from the [endpoint bounds](../../../research/formal/RapidReading.lean) and becomes false at equality. The actual range is unknown before a full read. We estimated a threshold of 0.125 for each reader from 256 training views. This rule offers no guarantee for a new page. Recheck repeated 23 of 1,100 intact reads with Whole and 35 with Transfer.

## What stayed identical

The same three procedures ran separately against the original versions of both readers. The check covered 1,100 photographs and 2,200 erasures for each combination, plus 384 timed requests per path. All 22,104 outputs retained their statuses, locations and files. Recheck changed individual scores by up to 0.0564. Direct reproduced the scores. Erasures can take an early exit or the ordinary path. We resampled whole passages 10,000 times and kept the original timing order and the board identity. There is no independent repeat of the old 8B measurement under current load.

Both readers contain 85,836,590 numbers including buffers (343,346,400 bytes). The extra half-precision language copy alone cost 156,728,836 bytes. Peak allocated GPU storage across all paths was 670 MB for Whole and 690 MB for Transfer. Restores took 0.64 and 0.54 seconds. The first Direct setup took 0.316 seconds and reused the compiled library on the second model. The [initial probe](probe.json) stopped over Python tuple and list storage before calibration. The rerun compared the actual serialized coordinate records and checked the PNGs and glyph streams byte for byte.

[Calibration](calibration.json) · [Six Lean results](proof.json) · [Run](calls.json) · [Actual comparisons](result.json) · [Implementation](../../../equisymbol/rapid_reading.py) · [Independent reconstruction](../../../research/rapid_reading/check.py)
