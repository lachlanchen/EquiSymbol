# Omitting an unused visual average

[Plan](protocol.md) · [Timing and equality records](result.json) · [Implementation](../../../../equisymbol/point_page.py) · [One-core measurement](../../../../research/cpu_optics/measure.py)

A single CPU core took 24.901 seconds to read and answer on eight printings with the original implementation and 3.737 seconds with the reduced calculation. These are median elapsed times for a complete warm pass, a **6.66×** improvement. Opening the pages alone took 23.433 and 2.349 seconds, a factor of **9.98**.

For each observed mark, the camera finds the strongest visual match, estimates its probability, and retains the information needed to compare each future question with the image. The earlier computation also formed a probability-weighted average of the possible marks. The six-block Bound reader uses the winning mark’s vector. Removing the matrix multiply for the unused average leaves the visual scores, normalization and every operation on the reading path intact. A reader that uses a mixture of possible marks would need the average.

## Original page timings

Median seconds to open each image over three passes. Columns show the number of proposed marks and time with or without forming the unused average.

| Collection | Print | Marks | Original (s) | Reduced (s) |
|---|---|---:|---:|---:|
| en-news | sans | 585 | 5.117 | 0.540 |
| en-news | serif | 587 | 5.191 | 0.579 |
| en-reviews | sans | 522 | 4.631 | 0.429 |
| en-reviews | serif | 522 | 4.685 | 0.412 |
| zh-news | sans | 191 | 1.271 | 0.135 |
| zh-news | serif | 190 | 1.429 | 0.146 |
| zh-reviews | sans | 106 | 0.639 | 0.077 |
| zh-reviews | serif | 106 | 0.528 | 0.076 |
| Repeated news | sans | 2338 | 20.589 | 1.988 |
| Repeated news | serif | 2344 | 20.762 | 1.902 |

The first original article in each of the four development collections was printed twice. A pass includes two questions per image with and without their contents, or 32 answers. The last two rows are an additional constructed length check using four copies of one article. A pass on that pair, including one question per image, fell from 41.853 to 4.513 seconds. It tests implementation equivalence with raw interval scores on long pages. The [long-page comparison](../../overlap-reading/protocol.md) makes the separate decision about usefulness.

All 30 pairs of executions agreed on the selected marks, confidence bits, positions, working images, original pixels and returned answers. All eight short pages also retained identical stored keys, gap flags, normalization and direct embeddings. Differences in a model’s perception of the two typefaces remain visible in the mark counts. This comparison has no fresh quality labels.

The CPU process spent 6.12 seconds loading the shared model and 4.42 seconds in initial warm-up including kernel preparation. Timed runs start with local image bytes and end with model replies, before audit serialization, browser transfer and display. The complete test took 236.47 seconds, with a 1,422,970,880-byte cgroup peak and zero swap. Each total is the median of complete passes. Independently computed component medians need not add to the total.
