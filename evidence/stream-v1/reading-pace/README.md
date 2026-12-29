# The reader can decide before it finishes cutting

For a Chinese passage and a typed question, overlapping the language calculation with the cuts that recover the original marks reduced the warm wait for a complete reply. On 96 pages with two questions, in three kinds of print, both implementations returned **identical intervals, original rectangles, glyph packets and display pixels** on all three passes. Both sometimes returned the wrong answer.

[Comparison plan](protocol.md) · [Implementation](../../../equisymbol/reading_pace.py) · [Pixel checks](seal.json) · [Paired results](result.json) · [Recount](check.json)

## Why the operations can overlap

The detector supplies the order and phase of peaks. Once these are available the language layers can begin. Any legal seam between neighbouring peaks leaves both peaks in their original order. The CPU can therefore find the boundaries of letters and project those boundaries to the input photograph while the GPU compares the contextual scores. The packet contains the caller's actual marks.

The [formal calculation](../../../research/formal/PictureSeams.lean) covers ordering, integer repair when two centres project to the same coordinate and the priorities of the native seam calculation. The [ten checked statements](kernel.json) do not certify an implementation or the quality of a cut. The implementation has an ordinary fallback. All 1,728 accelerated requests in this comparison used the new path.

## Time to a verified reply

Each column of seconds covers 576 calls. We issued three independent requests for every question and view, alternating the order of the two methods. The 95% intervals resample whole articles. Each method opened picture bytes from memory, printed the question, read both fields, returned an image and an EquiSymbol packet and checked both against the source. Input framing is included. There was no network delivery or disk access for the source during the clock.

| Original photograph | Ordinary (s) | Overlap (s) | Ratio (95% interval) | Median with overlap (ms) |
|---|---:|---:|---:|---:|
| Ruled PNG | 10.22 | 7.13 | 1.43 (1.40–1.46) | 11.6 |
| Proportional PNG | 16.36 | 9.95 | 1.64 (1.60–1.69) | 16.0 |
| Reduced JPEG | 13.38 | 8.18 | 1.64 (1.55–1.71) | 12.7 |

Excluding input preparation gave ratios of 1.59, 1.85 and 1.70. The [setup measurement](write.json) recorded 1.019 s to load Transfer and 0.733 s to prepare the new implementation. On the RTX 4090 D the allocator peaked at 378.4 MiB. The whole board used 9.39 kJ across setup and **both** methods, including unrelated activity. One pinned CPU thread was available.

The [8B comparison](../press-cmrc/) used a single earlier pass and included reading members of a local archive. It requires the right wording. Transfer requires the right physical locations. Against that reference the ratio of total time per 192 calls was 78.3 (75.4–81.3) in proportional type and 89.9 (84.5–95.2) on JPEGs. The smaller model got 21 and 19 pages wholly correct against 55 and 51. Neither quality nor speed reached the joint target. We use the original Transfer eye because the [training comparison](../reading-refocus/) missed its deployment criteria.

The first independent recount stopped when the verifier received its two arguments in reverse order. [Correcting the call interface](../../../research/reading_pace/check.py) left the saved timings and all outputs unchanged. The completed recount checked 3,456 new calls, 384 earlier ones and all 15 intervals.
