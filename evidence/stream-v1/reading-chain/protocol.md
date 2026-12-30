# Can the marks around an ambiguous shape improve an answer?

[Hands](../writing-hands/) reduced transcription error yet missed 439 of 512 questions in two unfamiliar Chinese faces. Its CPU replay matched the number of exact answers on those pages but changed seven returns there. The devices are not interchangeable. On the same pages the CPU made no credit changes between UKai and Long Cang compared with GPU totals. We retain both measurements.

A local choice can conflict with the surrounding word. [ABINet](https://arxiv.org/abs/2103.06495) uses an iterative language model in scene text recognition. [VisionLAN](https://arxiv.org/abs/2108.09661) learns linguistic dependencies within visual recognition. Here we test a small, separately learned dependence between visual addresses. We aim to find the highest scoring reading of an entire line, preserve every observed glyph and location, then measure answers. There is no word list, requested answer or language label in the decoder.

## Intervention

Freeze the training, weights, line boundaries and alignments of Hands. Train a directed measure of adjacency solely on the first 65,536 genuine Chinese training strips of the [paired camera](../paired-type/). Each contains 24 addresses. Exclude transitions touching the unknown address or leaving the 128 by 64 table. Do not cross a line boundary, read the later shuffled examples, use held text, or run a dictionary query. Keep the inventory identity and counts.

Let n be the number of surviving pairs, c the count for two addresses, l the number starting at the first and r the number ending at the second. Assign zero evidence to absent pairs and otherwise use

    w = min(3, log(1 + (c / (c + 4)) * n * c / (l * r))).

The log is natural. The first factor discounts uncommon pairs. Neither shape alone earns an edge. Fit once. No tuning on the new replies. Train only on the recorded grid choices. All features are available from visual addresses without knowing their Unicode readings.

Fix the runs in the greedy path. Outside the grid or at the unknown address copy the observed proposal verbatim. For each consecutive block of ordinary grid emissions, keep the same observed boxes. At each position assign a cost to a new row equal to the positive part of the original row's average log score minus the proposed row's average log score on its entire run of frames. Proceed analogously for columns. Both scores come from the same conditional grid predictor. Use round to nearest even in units of 1/4096 nat for each cost and edge. A run's two costs add.

* Local preserves the camera's original decisions with no edges.
* Forward maximizes the sum of edges in reading order minus the sum of costs, for the whole block.
* Backward uses the same trained edges in the opposite order.

Break ties by minimizing the number of edits and then preferring the lexicographically earliest grid sequence read from the end. This is a second inference on fixed glyph sites. Identical neighbors stay distinct. Never modify the raw stream, boundaries, intervening unknowns or the downstream answering rule. A new reading can be wrong even when it increases the score.

Remove a candidate only if its cost exceeds the sum of the two maximum possible incident gains (one at an end, zero in an isolated site). Protect ties. Compute exact maximum-score paths on the remaining candidates. Check exhaustive small alphabets, a real training sample and a standalone Lean argument about this pruning and the sequence optimization. Bound and count the stored edges and the additional work at inference.

## Fixed CPU test

Use the same 256 previously studied [two-question articles](../two-questions/) and earlier, intact and displaced [handwriting pages](../writing-hands/sheets.json). Use one thread, no graphics processor. First verify the source and train the graph without reading any held labels. Read each original image through the actual camera. Keep both original questions in order in each session. Emit all three decisions using the same captured scores. Each reader receives only its own history.

* Primary comparison on the 128 Chinese passages with the two unfamiliar layouts. Two typed questions per page, 512 answers per arm. Also repeat with the fixed displaced pages. No change to the wording.
* Retention on two earlier layouts in English and Chinese. Two typed questions per page, 512 per language per arm.
* Additional operational test on both unfamiliar faces with each Chinese question presented as a PNG in the basic 24 px face of the same renderer. Keep all 512 answers per arm. The network sees only images. No display labels or source metadata.
* Report transcription and workload separately on the 768 diagnostic strips, including both shuffled groups. These lines were used for the earlier diagnostic. A change of errors on shuffled text can indicate a cost of the prior.

Verify drawn inputs, locations, candidate scores, displayed and original answers before computing the grades. Compare Local traces against the existing CPU archive on typed inputs, including discrepant replies. Preserve the original grades. Compare the distinct operators on their own outputs. No scoring against marked test pools. No independent new articles or general handwriting claim.

## Decision

Count every failed or unavailable question as a miss. Use the earlier exact, F1 and per-page character error definitions. Estimate paired changes by resampling 128 whole article indices uniformly with replacement, preserving all faces and questions for each index. Use 10,000 draws from NumPy PCG64(30270130), first English then Chinese. Use linear 2.5 and 97.5 percentiles. Intervals are descriptive and conditional on these familiar materials.

Require positive lower limits for Forward over Local in both exact answer gain and edit reduction on the primary layout pair. Also require a positive lower limit for exact gain over the displaced inputs, at least 97% delivery on each intact group, and lower limits above minus three percentage points in exact change on the two earlier groups and the all-image group. Require a positive lower limit for edit reduction over Backward before attributing a gain to reading order. A qualifying result requires an independent recount, fresh application check and measured cost for an optional CPU camera. No replacement of existing defaults. A failed result remains diagnostic.

One serial owner, one CPU, 11 GiB host memory or less, zero swap, four hours per step, five GiB new local storage. Restrict the public record to source, aggregate numerical evidence, proofs and addresses. Keep weights, adjacency tables, private test material and returned answers on the workstation.
