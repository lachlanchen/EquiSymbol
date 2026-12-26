# What does the model read from a stream of unlabelled marks?

A recognizer can miss precisely the part of a page a reader needs. In particular a transmitted list of words can omit a numeral, an arrow or a spelling outside the alphabet. Test whether the frozen language model can answer real questions from a representation made exclusively of movable marks on white. Treat position and missed ink as separate interventions. This comparison reuses the [paired collection](../positioned/protocol.md) and the frozen 8B Ink reader, including its known strengths and failures on intact pages. It measures dependence on these particular views. It cannot establish generalization to new pages.

## Representation

Use the same 16,205-parameter detector and threshold on all 1,643 pictures and question images in the original collection. Keep every proposal in reading order, including complete overlaps. Mask the union of the rectangles. Divide remaining nonwhite pixels into marks no larger than 32 × 32. Within each such tile, recursively compare the tight nonwhite bounding box to the sum from its two half-tiles. Split the longer axis, width first on ties, by its integer midpoint down to side four. Empty cells cost zero. Charge 16 units per nonempty mark plus four times its area and prefer a single box on ties. This measures raw area and an address charge. It does not estimate entropy. Group marks into ordinary EQG packets with no text, detector guesses or hidden page image. Keep their geometry, roles, detector line and score in a separate index. Decode at the receiving end. Neither the old residual image nor a text fallback is allowed there.

Require equality of every RGB byte and every original proposal before any inference. Decode every cell again against the original pixels and verify exact coverage outside proposals. Distinguish boxes, which may contain whole words or pictures, from the small fill-in marks, which can contain parts of letters, paper texture or diagrams. Report both mark counts, the objective against unsplit tiles, actual transmitted bytes, times and empty detections. Include arbitrary unfamiliar marks and an edit. The sparse representation can expand dense photographs.

## Test of use

Fix the original paired 512 open reading and 128 book questions before any scoring. The page is supplied. Use the final Ink weights fixed by the [rotation comparison](../reading-rotation/README.md) and freeze every stage. Always feed the complete reconstructed question as a picture. Render each source in four ways.

* **Complete** puts all marks at their original coordinates.
* **Words** retains only detector proposals there.
* **Remainder** retains only the smaller marks there.
* **Strip** removes the proposal coordinates, retaining detector order and original box pixels. Compose a new strip with the standard 928-pixel width and wrapping rule. Use a white input at original dimensions when no proposals were returned. This changes geometry, context and possibly resolution. Give neither empty condition an automatic zero.

Use the same visual reader, prompt convention and task caps as [page search](../page-search/protocol.md). Keep the original singleton image transformations. Batch by length within view, using at most eight questions and 4,096 padded positions per batch. Check identical prompt IDs, question planes and position arrays across the three fixed-geometry views. Seal all 2,560 answer records, actual packets and stops before joining the original keys. Use the original exact-spelling and natural-stop rule for each answer. The principal unit is a page with both questions correct. Report separate 95% paired percentile intervals by task with 10,000 PCG64(1200361) resamples of pages using the same draws per contrast. Also report the two open-reading languages separately.

Call the original proposals sufficient on this collection only if Words exceeds Remainder and is within five percentage points of Complete, with both respective lower limits strictly above zero and −0.05 on each task. Require both task lower limits for Words minus Strip strictly positive for evidence favoring spatial placement over reflow. Report all counts and changes, including caps, erasures and failures. Do not drop the smaller marks as a user default. Prior [2B](../positioned/protocol.md) results are a separate experiment with different writers.

Serialize the jobs. Allow two hours of CPU preparation, two hours on one RTX 4090 D for generation, and an hour each for closure, scoring and independent recount. Use one CPU, up to 20 GiB host memory, 22 GiB peak allocated GPU and zero swap per job. Keep original pages, questions and responses private. Publish aggregate evidence, source addresses by digest, code and tests.
