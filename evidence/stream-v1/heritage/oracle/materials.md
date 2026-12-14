# Which images measure transfer?

The [HUST-OBC collection](https://www.nature.com/articles/s41597-024-03807-x) offers both a catalogue of assigned signs and images without a settled name. On the official test split, 2,452 of 7,696 outlines match earlier source shapes at Dice similarity of at least 0.93. Another check found 208 byte-for-byte repetitions from the original training and validation partitions. The exclusions overlap. To measure reading across collections we retained **4,869 drawings in 1,268 categories**, with every category represented in the example bank.

[Selection rules](sources.md) · [Archive and counts](sources.json) · [Independent implementation](../../../../research/check_stream_oracle_data.py) · [Recount](source-check.json)

| Partition | Published images | Distinct eligible images | Categories | Unique spelling | In earlier sign vocabulary |
|---|---:|---:|---:|---:|---:|
| Examples | 61,662 | 40,991 | 1,564 | 33,542 | 27,339 |
| Validation | 7,706 | 4,847 | 1,257 | 4,029 | 3,290 |
| Test | 7,696 | 4,869 | 1,268 | 4,066 | 3,316 |

The last two columns count eligible images. Of 1,588 categories, 173 group multiple earlier IDs. The [publisher](https://github.com/Pengjie-W/HUST-OBC/tree/19753c1f4378f10bbeb8e4d4030c4a1c23846edb/Validation) assigns one ID to this group in the validation task. We retain those groups for matching. We compare a predicted character with a literal reference only for the other 1,415 categories. The 3,316 test drawings with a literal reference in our earlier sign vocabulary span 962 categories. Separately, we retained 1,024 distinct unassigned shapes for observation of naming and image retention.

We compared against 484,134 distinct binary silhouettes from earlier training, development and test images, including print controls. For validation we also compared against all publisher training drawings. For test we added all validation drawings. Within a split we removed every conflicting group before keeping the first member of each unambiguous outline. All five provenance letters are represented. The rule can still miss a new tracing or a small displacement.

The [first screen](../../../../research/stream_oracle_overlap.cpp) bounds Hamming distance from below by counting ink in sixteen bands. The [second](../../../../research/stream_oracle_recount.cpp) bounds intersection from above in sixteen square blocks. Both compute exact pixel overlap for surviving candidates. For ink areas *a*, *b* and differing pixels *h*, a nonempty pair crosses the threshold precisely when 100*h* ≤ 7(*a* + *b*). The second implementation also decoded the source again and calculated the 48-to-32 area threshold with integer weights. It reproduced every image, selection flag and count for 78,088 records. We inspected the first two images per provenance and split against the normalized inputs, 38 pairs including the four sources of unassigned signs. Thin strokes sometimes lose contrast on reduction. We left all observations in their original order.

This is an archive check. No predictions were involved. Timings on one CPU were 53.9 s and 154.6 s for preparation and verification respectively. Registry SHA-256 values are in the linked receipts. Under the noncommercial terms described in the source article, local files retain the original credits and are used here for research. The private images and mappings are not distributed.
