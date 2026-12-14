# From two glyph streams to the selected ink

The primary clock starts with the anonymous cells of one question and its passage in memory. It ends at the unlabelled output cells and their protected address. It includes visual measurement, all device transfers along that path, selection and the copy. It excludes text rendering, image segmentation, disk input, context reuse and other questions. Only the original intact pictures are measured. Do not infer an upload latency or a general language speed from that boundary.

Select 64 questions independently of outcomes in original order.

* 16 from the additional DuReader paragraph analysis free of detected overlaps
* The first 16 paired XQuAD IDs in English order, both languages
* Eight English and eight Chinese questions from the additional MLQA comparison

Use the original trained weights. Compare Pages, Shift, Together, Teach, Vote and the same Vote reader with the final vote computation removed. The last path retains the weight file but skips its interior projection entirely. Measure one CPU thread separately from one GPU with a single host thread. Use one warm round and six full rounds rotating the six readers through every order position. Synchronize at each request boundary. Report the median round time, median and 95th percentile request times and the ratio of median round times. Charge shared modules to each reader that needs them.

In a separate instrumented round, time each camera, neural scoring and output. For Vote, further divide scoring into shared states, endpoint band and interior support including its final addition. Synchronize each boundary here. These extra synchronizations make the component round unsuitable for the speed ratio. In every round check both the address and returned image against the original batch of 16. Report any differences, including changes on single requests. Store the individual timing and address records privately. Publish only aggregates and file digests. Never edit the original corpus grades to match a timing run.

Limit each run to 90 minutes, one host core and zero swap. Allow up to 5 GiB for CPU replay, or 14 GiB host memory and less than 18 GiB allocated on one GPU. Report peaks for the comparison process that holds all readers together.
