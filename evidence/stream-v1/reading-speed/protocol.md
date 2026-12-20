# Can the line camera share the writer's device?

[Input and output streams](../reader-access/protocol.md) · [Which view to read](../print-transfer/protocol.md) · [Opening a large scan](../reader-access/resolution.md)

The line camera alone took 881 seconds for 3,019 test pictures on one core. A profile on the first two training images from each of the three new sources attributed 70% of its running time to convolutions and SiLU. The language model already runs on a GPU. Move the frozen optical network to that same device for an optional mode. Preserve the original data types and use full float32 precision for the optical products. Leave image decoding, line construction, segmentation, prefix search, selection and the writing network unchanged. No extra training. Keep the CPU camera as the reference. The experiment concerns a photographed question or a single attached page.

## Content

Use every image in the [public comparison](../print-transfer/protocol.md), 128 held problems per collection in two printings. Include all 84 SROIE training scans that exceeded the line-camera area, using their ordinary reader view as a page. Verify the regular mode against the original test records for the same images. Do not open SROIE test data or question references. Score no new answers.

Require identical decoded page pixels and model input on all 852 presentations. Compare the ordered locations of measured character cuts, the extracted glyphs and the proposed reading separately. Count missing positions, orientation changes and any change in the view selected by the line camera. Report changes of confidence separately from changes of the physical crops. Preserve at least 99% of the complete cut sequences and proposed readings on each source group to recommend the optional mode for ordinary photographs. Allow use with the optional choice of view only if the presented model inputs agree on every question in the comparison.

## Speed

Use the installed page writer with step replay. Keep the same visual path with the default photo input. Execute both cameras on the first four questions per group in the 128-problem comparison, both prints. Run three complete paired passes alternating which camera goes first. Warm on one pictured training question before timing. Require exact agreement of stops, visible glyphs, original decision marks and feedback between both versions, including repeated passes. Charge all steps from raw file bytes to a complete output packet in host memory and report the median pass time and per-request distribution. No reuse of written answers, image features or prepared glyphs. Report camera time separately using the larger content comparison. Do not recommend an acceleration without lower median elapsed time on both the end-to-end comparison and the camera. A speed gain is a system result at this image size on this hardware.

Validate installation with the first two training photos from each source plus a large training scan before running the comparisons. Use at most one CPU core, 20 GiB host, 19 GiB allocated on one RTX 4090 D, no swap, 15 minutes for preflight and 90 minutes for measurement. Keep input and answer content private.
