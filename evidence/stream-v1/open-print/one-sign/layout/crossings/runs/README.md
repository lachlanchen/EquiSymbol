# A camera for a line of separated marks

A small network recovered complete runs in 58 of 74 regions from books on the history of Chinese characters. The region containing the line was supplied. Its count, orientation and boundaries were hidden. The previous general page reader recovered none of those runs. A serious error in the training labels and 20 false alarms on ordinary pages rule out automatic deployment of these weights.

## Measuring all marks in order

Each complete reply has the right number of marks and recovers at least 98% of each mark's dark ink. At most 2% of the marked ink in each returned position may belong to another reference mark. A stricter count requires all marked dark pixels and no foreign pixels. Geometry uses the longer side and a count rounded from the aspect ratio. Equal cuts keep the network's selected count and direction but remove its boundary scores. Rejected proposals use the previous camera for both learned conditions.

| Input | Images | Previous | Geometry | Equal cuts | Learned cuts | Strict | Median ms before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolated sign | 768 | 758 | 0 | 758 | 758 | 758 | 1.27 → 1.19 |
| Two square tiles | 768 | 166 | 768 | 203 | 202 | 188 | 77.42 → 26.32 |
| Same pairs compressed to squares | 768 | 61 | 384 | 4 | 4 | 2 | 72.99 → 4.69 |
| Three to eight unequal tiles | 564 | 6 | 94 | 130 | 456 | 443 | 262.06 → 6.24 |
| Scanned lines | 74 | 0 | 20 | 54 | 58 | 58 | 395.97 → 7.11 |
| Earlier illustrated pairs | 512 | 126 | 408 | 188 | 203 | 190 | 118.19 → 42.54 |

The test uses development sources. Horizontal and vertical views share the same marks. The increase over the previous camera on unequal runs was 79.8 percentage points (95% paired interval 76.6 to 83.0). The difference was 4.7 points (1.8 to 7.6) for native pairs and −7.4 (−9.2 to −5.7) for compressed pairs. On unequal runs the network recovered 177/188 from Hanziyuan, 138/188 from OBIMD and 141/188 from EvoBC. Among 468 accepted unequal runs the learned boundaries recovered 454, versus 128 with equal cuts at the same count and orientation.

For the four book sources the complete counts were 34/46 (Dou), 8/8 (Evolution, volume 2), 6/8 (supplement) and 10/12 (Thousand). These 74 regions come from 32 pages with earlier annotation and review. For 62 accepted book runs, 58 were complete with learned boundaries and 54 with equal cuts. The gain over the old reader includes finding the direction and count. The camera alone supplies neither a date nor a reading. Timing is for one CPU, for the image-to-stream call alone. Different routes perform different amounts of work, and an incorrect answer can be fast.

## Diagnosis and decision

In the [training compositor](../../../../../../../research/prepare_stream_run_camera.py) the two equal-width styles passed the vertical flag directly to NumPy as the concatenation axis. Axis zero adds rows. A false vertical flag therefore produced a vertical image labelled horizontal. A true flag did the reverse. This affected 13,004 equal and 9,898 compressed training examples. The unequal drawings, actual book runs and evaluation geometry used separate correct operations. Of the 726 compressed pairs admitted by the learned layer, **all 726 had the wrong orientation**. The failure cannot be attributed to irrecoverable visual ambiguity on this evidence.

The model also proposed splitting 4/490 paragraphs, 10/956 book inputs and 6/312 page views. No previous whole-sign decision changed. All 1,832 accepted partitions reconstructed their original RGBA image through visible frames. Lossless partitioning allows inspection of mistakes. It does not prevent them.

One RTX 4090 D fit the 234,318 parameters in 8,192 updates over 2,097,152 presentations (54.3 s including setup and checks, 2.52 GiB peak allocation). The board counter rose by 10.63 kJ over the measured interval, including any other activity on that board. The previous camera stays in service. The original training arrays, model, source pixels, emitted frames and item grades are retained locally. A correction must reproduce all training pixels before changing the affected orientation labels, then check a further set of drawings.

[Design](design.md) · [Inputs](source.json) · [Training images](examples.json) · [Fit](fit.json) · [Frozen predictions](freeze.json) · [Results, paired intervals and book breakdown](result.json) · [Boundary algorithm](../../../../../theory/ink-run.md)
