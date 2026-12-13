# An editable visual layer with a shared reader

One cell can be displayed even when there is no text for it. Its binary
packet carries the image geometry, original RGBA values and an intermediate
feature vector. A reader with the same prototype table can also reconstruct
the original scores. A single optional reading edit has its own field.
The unedited packet contains no automatic character ID. The visible pixels
remain available even after an intervention or a change of reader.

| Previously measured set | Handwriting | Other scripts and print |
|---|---:|---:|
| Images | 7,020 | 645 |
| Original full field recovered | 7,020 | 645 |
| Complete undo | 7,020 | 645 |
| Median bytes, dense score wire | 219,960.5 | 202,753 |
| Median bytes, feature wire | 20,997.5 | 3,666 |
| Median bytes, original uncompressed RGBA | 262,144 | 4,200 |
| Median bytes, expanded feature activation | 65,536 | 8,192 |

Moving the final projection to the receiver reduced median transmitted
bytes by factors of 10.48 and 55.31 on these sets. Both formats carry
exact image data. This comparison includes a lossless compressor. It
does not imply a similar saving over PNG, or a reduction in reader
parameters. The receiver needs 32,008,560 bytes of reader weights for
classification. Only pixel recovery is independent of the reader.

For batched capture the low-order correction occupied a median 141 bytes.
The largest correction set involved eleven scores. The checks on
the original inscriptions, print and other material used singleton capture,
where no correction was needed. All 15 downstream checks ended normally
with exact pictures, including the order changes. Among the 7,020
handwriting cases, 3,329 received a reading, 3,650 remained uncertain
and 41 received the group decision. Fidelity preserves the old errors.
These are repeated transport tests using the same weights and hardware.
They establish no gain in transcription accuracy.

The [protocol](plan.md), [measured result](result.json),
[format](../../../../../../radial/stream_feature_carrier.py),
[bridge](../../../../../../radial/stream_feature_bridge.py) and
[checker](../../../../../../research/check_stream_feature_carrier.py)
describe the limits and cost. The one-core check took 656.2 s, peak
911,003,648 bytes with zero swap. The handwriting source is
[HCSU](https://huggingface.co/datasets/Tongji209/HCSU/tree/77b5185a2b1405beea27ba1bc424b06787241bd8)
under CC BY-NC 4.0. The evaluation images, per-image readings and
research-use model are local.
